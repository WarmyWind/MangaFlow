import type { CharacterLayeredSlots } from '../types/studio';

export interface DriftWarningItem {
  code: string;
  severity: 'high' | 'medium' | 'low' | string;
  character_id: string;
  character_name: string;
  field: string;
  matched_text: string;
  title: string;
  reason: string;
  suggestion: string;
}

export interface DriftLintCharacterInput {
  id?: string;
  name?: string;
  slots?: Partial<CharacterLayeredSlots>;
  consistency_notes?: string;
}

interface LocalDriftRule {
  code: string;
  severity: 'medium' | 'low';
  title: string;
  pattern: RegExp;
  reason: string;
  suggestion: string;
  cleanReplacement: string;
}

const NEGATED_PREFIX_RE =
  /(?:^|[\s,，;；(（/、]|洁净|光滑|素净|完全|彻底|纯)(?:无|没有|去掉|移除|去除|取消|禁止|避免|不要|不带|不含|零|no|zero|without|avoid|remove|clean\s+of)\s*$/i;

const LOCAL_DRIFT_RULES: LocalDriftRule[] = [
  {
    code: 'MICRO_DRIFT_NECK_SEAM_LED',
    severity: 'medium',
    title: '颈部微细接缝 / 微型指示灯（高漂移风险）',
    pattern:
      /颈窝[^，。；;\n]{0,12}(?:接缝|指示灯|微光灯|微灯)|颈部[^，。；;\n]{0,10}(?:细缝|接缝|微光|指示灯)|咽喉[^，。；;\n]{0,10}(?:指示灯|微光|接缝|微点)|喉部[^，。；;\n]{0,8}(?:接缝|指示灯)|neck\s+(?:seam|slit|panel\s+line|led|indicator)|throat\s+(?:seam|led|dot|indicator)/gi,
    reason:
      '常规分格中角色颈宽仅约 40–90px，模型极易把细接缝/微灯漂移成纯黑机械高领、粗竖条或杂线。',
    suggestion:
      '建议改为干净素净的脖颈，用大块面结构特征（如耳部接口、肘腕机械关节、服装剪裁）承担辨识度。',
    cleanReplacement: '干净素净脖颈',
  },
  {
    code: 'MICRO_DRIFT_FACIAL_MOLE_MARK',
    severity: 'medium',
    title: '眼角泪痣 / 微型面部痣点（高漂移风险）',
    pattern:
      /泪痣|眼角[^，。；;\n]{0,6}(?:小痣|痣)|脸颊[^，。；;\n]{0,6}(?:小痣|微疤)|眉心[^，。；;\n]{0,6}(?:小印|朱砂点)|tear\s+mole|beauty\s+mark\s+under\s+eye|tiny\s+(?:facial|cheek)\s+(?:mole|scar)/gi,
    reason:
      '小于 8px 的面部点状标记在多角度和中远景分格中极易忽隐忽现、左右眼互换或变成脏点。',
    suggestion:
      '建议取消面部微痣设定，改用稳定的大块面特征（发型分缝、挑染、眉型、眼镜或领型）区分角色。',
    cleanReplacement: '洁净无瑕脸庞',
  },
  {
    code: 'MICRO_DRIFT_TINY_ASYMMETRIC_JEWELRY',
    severity: 'low',
    title: '微小单侧耳钉 / 鼻钉 / 领针（易丢失或镜像漂移）',
    pattern:
      /单侧[^，。；;\n]{0,8}(?:小耳钉|耳钉|耳环)|微小[^，。；;\n]{0,6}(?:耳钉|胸针|领针)|鼻钉|tiny\s+asymmetric\s+(?:earring|stud)|micro\s+lapel\s+pin|tiny\s+nose\s+stud/gi,
    reason: '单侧极小饰品在翻面构图和半身格中容易丢失、变对称或左右颠倒。',
    suggestion: '建议改为尺寸更明确的对称配饰，或升级为醒目的大轮廓标志物（如宽领结、耳罩、手表）。',
    cleanReplacement: '对称醒目配饰',
  },
  {
    code: 'MICRO_DRIFT_MICRO_TATTOO_TEXT',
    severity: 'medium',
    title: '皮肤微小文字 / 编号 / 条形码纹身（易乱码漂移）',
    pattern:
      /(?:锁骨|手腕|颈侧|脖颈|手臂)[^，。；;\n]{0,10}(?:编号|条形码|文字纹身|微字|字符)|micro\s+tattoo|barcode\s+on\s+(?:neck|wrist)|serial\s+number\s+on\s+skin/gi,
    reason: '生图模型难以在皮肤小区域稳定复现固定数字或条形码，极易变成乱码噪点。',
    suggestion: '建议移除常驻皮肤文字/编号，仅在剧情特写镜头作为独立视觉道具呈现。',
    cleanReplacement: '干净无纹皮肤',
  },
  {
    code: 'MICRO_DRIFT_INTRICATE_FILIGREE',
    severity: 'low',
    title: '复杂固定微细暗纹 / 皮肤电路细纹（易每格走样）',
    pattern:
      /(?:皮肤|蒙皮|脸颊|小臂)[^，。；;\n]{0,10}(?:极细电路纹|细密电路|微细拼缝线|有机蒙皮拼缝线|蒙皮细缝)|复杂蕾丝暗纹|细密金丝刺绣|intricate\s+lace\s+filigree|fine\s+circuit\s+lines\s+on\s+skin/gi,
    reason: '极细固定暗纹在不同分格比例下无法保持拓扑一致，容易产生杂线或 AI 塑料感。',
    suggestion: '建议弱化为大块面材质或剪裁特征（如金属关节环、折褶轮廓、双色拼接）。',
    cleanReplacement: '简洁大块面质感剪裁',
  },
];

function isMatchNegated(text: string, startIdx: number): boolean {
  const prefix = text.slice(Math.max(0, startIdx - 18), startIdx);
  return NEGATED_PREFIX_RE.test(prefix);
}

/**
 * Instant client-side Anti-Micro-Drift Linter mirroring backend `audit_character_design_drift_risk`.
 * Provides 0ms live warning chips as users type in Character Bible & Character Templates.
 */
export function lintCharacterDriftLocal(ch: DriftLintCharacterInput): DriftWarningItem[] {
  const cid = String(ch.id || '').trim();
  const cname = String(ch.name || cid || '未命名角色').trim();
  const slots = ch.slots || {};
  const fields: [string, string][] = [
    ['slots.head', String(slots.head || '')],
    ['slots.upper', String(slots.upper || '')],
    ['slots.lower', String(slots.lower || '')],
    ['slots.signature_anchor', String(slots.signature_anchor || '')],
    ['slots.canonical_palette', String(slots.canonical_palette || '')],
    ['consistency_notes', String(ch.consistency_notes || '')],
  ];

  const warnings: DriftWarningItem[] = [];
  const seen = new Set<string>();

  for (const rule of LOCAL_DRIFT_RULES) {
    if (seen.has(rule.code)) continue;
    let hitField = '';
    let hitText = '';
    for (const [fname, ftext] of fields) {
      if (!ftext) continue;
      rule.pattern.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = rule.pattern.exec(ftext)) !== null) {
        if (!isMatchNegated(ftext, m.index)) {
          hitField = fname;
          hitText = m[0].trim();
          break;
        }
      }
      if (hitText) break;
    }
    if (hitText) {
      seen.add(rule.code);
      warnings.push({
        code: rule.code,
        severity: rule.severity,
        character_id: cid,
        character_name: cname,
        field: hitField,
        matched_text: hitText,
        title: `「${cname}」存在高漂移微细设定：${rule.title}`,
        reason: rule.reason,
        suggestion: rule.suggestion,
      });
    }
  }
  return warnings;
}

function cleanTextForDrift(raw: string): string {
  if (!raw) return raw;
  let result = raw;
  for (const rule of LOCAL_DRIFT_RULES) {
    rule.pattern.lastIndex = 0;
    result = result.replace(rule.pattern, (match, ...args) => {
      const offset = typeof args[args.length - 2] === 'number' ? (args[args.length - 2] as number) : 0;
      if (isMatchNegated(result, offset)) return match;
      return rule.cleanReplacement;
    });
  }
  return result
    .replace(/[，,]\s*[，,]+/g, '，')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

/**
 * 1-Click local Anti-Micro-Drift optimizer returning cleaned slots & consistency_notes.
 */
export function autoCleanCharacterDriftLocal(ch: DriftLintCharacterInput): {
  slots: CharacterLayeredSlots;
  consistency_notes: string;
  changedCount: number;
} {
  const s = ch.slots || {};
  const nextSlots: CharacterLayeredSlots = {
    head: cleanTextForDrift(String(s.head || '')),
    upper: cleanTextForDrift(String(s.upper || '')),
    lower: cleanTextForDrift(String(s.lower || '')),
    signature_anchor: cleanTextForDrift(String(s.signature_anchor || '')),
    canonical_palette: cleanTextForDrift(String(s.canonical_palette || '')),
    monochrome_translation: String(s.monochrome_translation || ''),
  };
  const nextNotes = cleanTextForDrift(String(ch.consistency_notes || ''));
  let changed = 0;
  for (const k of ['head', 'upper', 'lower', 'signature_anchor', 'canonical_palette'] as const) {
    if (nextSlots[k] !== String(s[k] || '')) changed += 1;
  }
  if (nextNotes !== String(ch.consistency_notes || '')) changed += 1;
  return { slots: nextSlots, consistency_notes: nextNotes, changedCount: changed };
}
