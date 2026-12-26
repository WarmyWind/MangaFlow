# MangaFlow 角色视觉锚点库与职业分镜技法规范

> 融合 `manga-editor-desu` 实测方法论与 `moss-manga-studio` 数据驱动设计，供人类创作者与 AI Agent 共用。

## 一、高辨识度角色唯一视觉锚点库（防止跨格换脸/角色混淆）

AI 生图区分不同角色最稳的手段不是泛泛写“帅气/漂亮”，而是为每人绑定 **1 个不可替代的剪影/局部锚点**，并固定写入 `slots.signature_anchor`：

| 类别 | 推荐高稳定锚点（英文） | 适用题材 |
|---|---|---|
| **发型锚点** | `prominent single stray ahoge`, `blunt straight bangs with hime-cut sidelocks`, `twin slender braids with small silver chime bells`, `high side ponytail with wide ribbon`, `undercut swept-back hair with white streak` | 全题材（剪影识别度最高） |
| **面部/眼部锚点** | `round vintage jeweler's monocle over left eye`, `thin vertical scar across right eyebrow`, `beauty mark under left eye`, `round tortoiseshell glasses`, `eyepatch over left eye` | 青年/悬疑/奇幻 |
| **头饰/颈饰锚点** | `twin 5-petal floral hairpins with short tassels`, `geometric diamond circular halo`, `crescent moon cloak clasp brooch`, `high-collar scarf with diamond stripe` | 奇幻/古风/校园 |
| **服饰分层铁律** | `head`（脸/发/锚点）必带；`upper`（领口/上衣）仅中景与全景带；`lower`（裤/裙/鞋）**仅全身格带** | 彻底杜绝“特写格塞进鞋子和分身” |

## 二、黑白网点漫画“去色转译”速查表

在 `color_mode: monochrome` 下，严禁把红/蓝/金/粉等色相词直接喂给生图模型，改用明度与网点层级描述：

| 彩色设定（人看） | 黑白网点转译（给生图模型） |
|---|---|
| 黑发 / 深蓝发 | `jet-black inked hair with crisp white highlight strands` |
| 浅金 / 白发 / 银发 | `pure white uninked hair with fine line strands` 或 `pale light-toned hair` |
| 红裙 / 红领巾 / 深棕外套 | `dark-gray halftone screentone ...` |
| 浅灰 / 米色 / 粉棕 | `soft mid-gray screentone ...` |
| 白色上衣 / 衬衫 | `crisp white unshaded ... with clean fold lines` |

## 三、职业日漫镜头与阅读节奏 6 条铁律

1. **层沟宽于列沟**：上下行间距（`tier_gutter` ≥ 24px）必须明显大于同行左右列间距（`col_gutter` ≈ 12–14px），引导视线自然走完“右→左，再换行”。
2. **打破“全员直视镜头”**：对话/行动格默认使用 `looking at another` / `looking to the side` / `profile` / `over the shoulder`；仅在页尾翻页钩子或高潮冲击格才使用 `looking at viewer`。
3. **防参考图姿态复制（Anti-Pose-Leakage）**：挂载静态三视图设定表时，分镜提示词必须显式声明镜头俯仰、动态肢体动作与反打视角，禁止让模型把立绘原封不动贴进场景。
4. **场景切换首格必建立**：跨页换地点时，新页第 1 格必须是 `establishing` 交代环境与光影方向；4 格以上页面必须至少有 1 格无人喘息格（`establishing`/`scenery`/`insert`）。
5. **气泡留白靠景别和头顶实体**：不要空写 `negative space`，而要名指人物头顶或侧方的具体环境要素（如月光窗格、树冠光斑、高挑穹顶）。
6. **局部小瑕疵用 `edit` 修图而非整格重抽**：遇到手指多一根、眼神偏斜、气泡尾巴错位等局部问题，用 `mangaflow edit` 单句指令修图并自动存版本，保留原构图。
