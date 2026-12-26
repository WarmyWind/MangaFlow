import React from 'react';
import { BookOpen, Sparkles } from 'lucide-react';
import type { StarterStoryItem } from '../types/studio';

export const BUILTIN_STARTER_STORIES: StarterStoryItem[] = [
  {
    id: 'starter_healing_scifi',
    title: '雨夜电车的旧发条',
    genre: '治愈科幻短篇',
    badge: '新手首选',
    pro_preset_id: 'healing_watercolor_moss',
    recommended_pages: 3,
    cover_gradient: ['#4f46e5', '#ec4899'],
    preview_hook: '暴雨停运的末班空轨站，年轻钟表师为一台快没电的旧型号报站机器人拧紧最后一圈发条……',
    story:
      '梅雨季的深夜，高架空轨末班车停运。二十五岁的钟表师林晓撑着透明雨伞走过站台，看见长椅上静静坐着一台早已停产的旧型号报站机器人“微光”。她的淡蓝瞳孔微微闪烁，白色的旧制服下摆沾着雨水，手里小心护着一枚生锈的铜色怀表。“先生，七号线的末班车……是不是已经开走了？”她轻声问。林晓蹲下身，从口袋里取出小巧的黄铜螺丝刀和备用发条盒，在昏黄路灯下微笑道：“没关系，我带你修好计时器，明天太阳升起前，第一班车一定会准时进站。”雨滴敲打着玻璃雨棚，微光轻轻点头，冰蓝色的眼眸重新亮起温暖的微光。',
  },
  {
    id: 'starter_campus_youth',
    title: '夏末天台的第七张谱',
    genre: '青春校园短篇',
    badge: '热血少年',
    pro_preset_id: 'shonen_bw_screentone',
    recommended_pages: 3,
    cover_gradient: ['#1e293b', '#4f46e5'],
    preview_hook: '文化祭前夜的晚风吹散了乐谱，沉默的吉他手与倔强主唱在夕阳天台立下最后一场演出的约定！',
    story:
      '夏末傍晚的橘红色夕阳斜照在教学楼天台铁丝网上。高二学生陆燃背着磨损的黑色吉他袋冲上天台，只见乐队主唱夏晴正踮脚去抓被海风卷走的第七张手写曲谱。“喂！别往护栏边靠啊！”陆燃纵身跃起，在漫天飞舞的五线谱纸页中一把攥住最关键的副歌总谱。夏晴喘着气转过头，短发在晚风里飞扬，眼中闪着不服输的光：“就算明天只有三个人在礼堂听，这首歌我们也一定要唱完！”陆燃咧嘴一笑，把谱纸拍在音箱上，拨响第一记清脆的强力和弦：“不止三个——明天让整栋教学楼都听见我们的声音！”',
  },
  {
    id: 'starter_mystery_fantasy',
    title: '雾港钟楼的倒转指针',
    genre: '悬疑奇幻短篇',
    badge: '赛博科幻',
    pro_preset_id: 'cyber_scifi_cinematic',
    recommended_pages: 3,
    cover_gradient: ['#0284c7', '#7c3aed'],
    preview_hook: '午夜零点，雾港大钟楼的指针突然逆行三分钟，霓虹迷雾中浮现出一张十年前失踪案的线索照片……',
    story:
      '浓雾笼罩的霓虹海港，侦探沈砚站在古老的蒸汽钟楼露台，手中全息怀表忽然发出急促蜂鸣。头顶巨大的青铜表盘在午夜零点猛然倒转三格，街面悬浮广告牌瞬间闪过一道奇异的青色电流。身穿深蓝长风衣的档案员白露快步推开铁门，举起一张泛黄的旧照片：“沈砚，十年前失踪的那班海雾列车，刚刚在第三号废弃站台重新发出进站信号！”沈砚拉起风衣领口，目光穿透霓虹雨幕望向漆黑海面，低声道：“看来时间并没有忘掉那晚的真相——我们只有三分钟赶到站台。”',
  },
];

const STARTER_STORY_ART: Record<string, string> = {
  starter_healing_scifi: '/art/starter_rain_tram.webp',
  starter_campus_youth: '/art/starter_summer_rooftop.webp',
  starter_mystery_fantasy: '/art/starter_clocktower_mystery.webp',
};

interface StarterStoriesStripProps {
  stories?: StarterStoryItem[];
  selectedStoryId?: string;
  onSelectStory: (story: StarterStoryItem) => void;
}

export const StarterStoriesStrip: React.FC<StarterStoriesStripProps> = ({
  stories,
  selectedStoryId,
  onSelectStory,
}) => {
  const list = stories && stories.length > 0 ? stories : BUILTIN_STARTER_STORIES;

  return (
    <div data-testid="starter-stories-strip" className="space-y-1.5">
      <div className="flex items-center justify-between gap-2 text-[11px]">
        <span className="font-semibold text-studio-secondary flex items-center gap-1">
          <BookOpen className="w-3.5 h-3.5 studio-accent-text" />
          <span>没写好剧本？点选 1 个精选示范短篇 10 秒体验：</span>
        </span>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
        {list.slice(0, 3).map((st, idx) => {
          const active = selectedStoryId === st.id;
          const artUrl =
            STARTER_STORY_ART[st.id] ||
            Object.values(STARTER_STORY_ART)[idx % 3];
          return (
            <button
              key={st.id}
              type="button"
              data-testid={`wizard-starter-story-${st.id}`}
              aria-pressed={active}
              onClick={() => onSelectStory(st)}
              className={`group rounded-xl border text-left overflow-hidden transition flex flex-col ${
                active
                  ? 'border-indigo-500 ring-2 ring-indigo-500/35 bg-studio-surface shadow-sm'
                  : 'border-studio-border bg-studio-surface/75 hover:bg-studio-surface hover:border-studio-borderStrong'
              }`}
            >
              <div
                className="relative h-14 px-2 py-1.5 flex items-start justify-between text-[10px] font-semibold text-white overflow-hidden"
                style={{
                  background: `linear-gradient(125deg, ${st.cover_gradient[0]} 0%, ${st.cover_gradient[1]} 100%)`,
                }}
              >
                {artUrl && (
                  <img
                    src={artUrl}
                    alt={st.title}
                    loading="lazy"
                    draggable={false}
                    className="absolute inset-0 w-full h-full object-cover transition-transform duration-500 ease-out group-hover:scale-105"
                  />
                )}
                <div className="absolute inset-0 bg-gradient-to-t from-black/70 via-black/25 to-black/20" />
                <span className="relative z-10 px-1.5 py-0.5 rounded-full bg-black/45 backdrop-blur-sm border border-white/15 truncate">
                  {st.genre.replace(/短篇$/, '')}
                </span>
                <Sparkles className="relative z-10 w-3 h-3 shrink-0 opacity-90 drop-shadow" />
              </div>
              <div className="p-2 space-y-0.5">
                <div className="text-[11px] font-semibold text-studio-text leading-snug line-clamp-1" title={st.title}>
                  {st.title}
                </div>
                <div className="text-[10px] text-studio-muted line-clamp-2 leading-snug">
                  {st.preview_hook}
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
