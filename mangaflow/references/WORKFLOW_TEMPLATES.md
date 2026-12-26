# ComfyUI 自定义工作流占位符规范（兼容 MOSS-Image / Anima / Qwen-Image-Edit / SDXL / Flux）

`mangaflow` 的 ComfyUI 引擎支持两种占位符语法，可直接导入任意 ComfyUI API 格式 JSON 工作流：
1. 传统 `%var%` 语法（向后兼容 `manga-editor-desu`）
2. **类型化默认值语法 `{{var}}` 与 `{{var:default}}`**（兼容 `moss-manga-studio` 规范！）

## 支持的内置占位符

| 占位符 | 注入类型 | 说明 |
|---|---|---|
| `{{prompt}}` / `%prompt%` | `str` | 编译后的正向提示词（Danbooru 或自然语言，取决于模型架构） |
| `{{negative}}` / `%negative%` | `str` | 动态装配后的负向提示词 |
| `{{width:1024}}` / `%width%` | `int` | 匹配当前画格比例的安全生成宽度 |
| `{{height:1024}}` / `%height%` | `int` | 匹配当前画格比例的安全生成高度 |
| `{{seed}}` / `%seed%` | `int` | 当前画格确定性随机种子 |
| `{{steps:24}}` | `int` | 采样步数 |
| `{{cfg:4.5}}` | `float` | CFG 引导强度 |
| `{{denoise:0.65}}` / `%denoise%` | `float` | 图生图 / 重绘 / 修图降噪强度 |
| `{{image}}` / `%image%` | `str` | 已上传至 ComfyUI 的原图/重绘底图/修图目标文件名 |
| `{{layout_image}}` | `str` | 整页布局线框图文件名（用于 MOSS-Image / ControlNet 整页布局控制） |
| `{{prefix}}` / `%prefix%` | `str` | ComfyUI `SaveImage` 输出文件前缀 |

## 三种自定义工作流配置位

在 `config.yaml` 的 `comfyui:` 段中配置即可零代码接入任何新模型：
- `custom_workflow_t2i`: 单格或整页文生图工作流（支持 Anima / Flux / MOSS-Image）
- `custom_workflow_i2i`: 漫画重绘 / ControlNet 结构保持工作流
- `custom_workflow_edit`: 局部自然语言修图工作流（如 Qwen-Image-Edit / Flux Kontext，只需含 `{{image}}` 与 `{{prompt}}`）
