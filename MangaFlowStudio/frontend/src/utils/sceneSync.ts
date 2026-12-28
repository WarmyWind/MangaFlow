import { ApiError, studioApi } from '../api/client';
import type { PageScene, SceneBubble, SceneSticker } from '../types/studio';

type Items = { bubbles: SceneBubble[]; stickers: SceneSticker[] };
type Pending = { base: PageScene; local: Items };
type ConflictChoice = 'local' | 'remote';

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

// Deletions are edits too. An unrelated addition on another client must survive a local save.
export function mergeItems<T extends { id: string }>(
  base: T[], local: T[], remote: T[], resolve: () => ConflictChoice,
): T[] {
  const previous = new Map(base.map((item) => [item.id, item]));
  const mine = new Map(local.map((item) => [item.id, item]));
  const theirs = new Map(remote.map((item) => [item.id, item]));
  const merged: T[] = [];
  for (const id of new Set([...theirs.keys(), ...mine.keys()])) {
    const before = previous.get(id);
    const left = mine.get(id);
    const right = theirs.get(id);
    const item = same(left, before) ? right
      : same(right, before) || same(left, right) ? left
      : resolve() === 'local' ? left : right;
    if (item) merged.push(item);
  }
  return merged;
}

function mergeDraft(base: Items, local: Items, remote: Items, resolve: () => ConflictChoice): Items {
  return {
    bubbles: mergeItems(base.bubbles, local.bubbles, remote.bubbles, resolve),
    stickers: mergeItems(base.stickers, local.stickers, remote.stickers, resolve),
  };
}

// The editor flushes this queue before navigating. Keep the original base throughout a debounce
// and serialize PUTs so an older response can never displace a newer local edit.
export class SceneSaveQueue {
  private pending?: Pending;
  private sending?: Promise<void>;
  private timer?: number;

  constructor(
    private readonly apply: (scene: PageScene) => void,
    private readonly notify: (message: string) => void,
  ) {}

  get dirty() { return Boolean(this.pending || this.sending); }

  syncRemote(remote: PageScene) {
    if (!this.pending) return;
    if (this.pending.base.project_id === remote.project_id && this.pending.base.page === remote.page) {
      this.pending = {
        base: remote,
        local: this.pending.local,
      };
    }
  }

  schedule(scene: PageScene, local: Items) {
    this.pending = { base: this.pending?.base ?? scene, local };
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => {
      void this.flush().catch(() => { /* flush already reports the error and retains the draft */ });
    }, 280);
  }

  async flush(): Promise<void> {
    window.clearTimeout(this.timer);
    if (this.sending) return this.sending;
    if (!this.pending) return;
    this.sending = this.drain().catch((error) => {
      this.notify('页面尚未保存，已保留本地编辑。' + (error instanceof Error ? error.message : String(error)));
      throw error;
    }).finally(() => { this.sending = undefined; });
    return this.sending;
  }

  private async drain(): Promise<void> {
    let retries = 0;
    while (this.pending) {
      const draft = this.pending;
      const { base, local } = draft;
      let saved: PageScene;
      try {
        const result = await studioApi.putPageScene(
          base.project_id, base.page, local.bubbles, local.stickers, base.revision,
        );
        saved = { ...base, revision: result.revision, bubbles: result.bubbles, stickers: result.stickers };
        retries = 0;
      } catch (error) {
        if (!(error instanceof ApiError) || error.status !== 409 || ++retries > 3) throw error;
        const remote = (await studioApi.getPageScene(base.project_id, base.page)).scene;
        if (remote.active_language !== base.active_language) {
          throw new Error('画布语言已变化，请先在另一窗口切回原语言后重试。');
        }
        const merged = mergeDraft(
          { bubbles: base.bubbles, stickers: base.stickers ?? [] }, this.pending.local,
          { bubbles: remote.bubbles, stickers: remote.stickers ?? [] },
          () => window.confirm('同一气泡或贴纸在其他窗口也被修改。确认保留本地修改，取消则使用服务器版本。')
            ? 'local' : 'remote',
        );
        this.pending = { base: remote, local: merged };
        this.apply({ ...remote, ...merged });
        continue;
      }
      if (this.pending !== draft) {
        const newer = mergeDraft(local, this.pending.local,
          { bubbles: saved.bubbles, stickers: saved.stickers ?? [] }, () => 'local');
        this.pending = { base: saved, local: newer };
        this.apply({ ...saved, ...newer });
      } else {
        this.pending = undefined;
        this.apply(saved);
      }
    }
  }
}
