import { studioApi } from './client';
import type {
  CommercialPolishRequest,
  CommercialPolishResponse,
  HarmonizeSceneToneRequest,
  HarmonizeSceneToneResponse,
  ProjectWorkflowGatesResponse,
  ProjectWorkflowGatesUpdateRequest,
  StyleCoherenceAuditResponse,
  StyleLockResponse,
  StyleLockUpdateRequest,
  StyleTemplate,
  StyleTemplateApplyResponse,
  StyleTemplatesListResponse,
  WorkflowGuideResponse,
} from '../types/studio';

export const getStyleLock = (projectId: string): Promise<StyleLockResponse> =>
  studioApi.getStyleLock(projectId);

export const updateStyleLock = (
  projectId: string,
  patch: StyleLockUpdateRequest,
): Promise<StyleLockResponse> => studioApi.updateStyleLock(projectId, patch);

export const runStyleCoherenceAudit = (
  projectId: string,
): Promise<StyleCoherenceAuditResponse> => studioApi.runStyleCoherenceAudit(projectId);

export const harmonizeSceneTone = (
  projectId: string,
  opts: HarmonizeSceneToneRequest = {},
): Promise<HarmonizeSceneToneResponse> => studioApi.harmonizeSceneTone(projectId, opts);

export const polishProject = (
  projectId: string,
  opts: CommercialPolishRequest = {},
): Promise<CommercialPolishResponse> => studioApi.polishProject(projectId, opts);

export const getWorkflowGuide = (params?: {
  mode?: 'all' | 'novel2manga' | 'manga2manga';
  pages?: number;
}): Promise<WorkflowGuideResponse> => studioApi.getWorkflowGuide(params);

export const getProjectWorkflowGates = (
  projectId: string,
): Promise<ProjectWorkflowGatesResponse> => studioApi.getProjectWorkflowGates(projectId);

export const updateProjectWorkflowGates = (
  projectId: string,
  patch: ProjectWorkflowGatesUpdateRequest,
): Promise<ProjectWorkflowGatesResponse> => studioApi.updateProjectWorkflowGates(projectId, patch);

export const listStyleTemplates = (params?: {
  category?: string;
  architecture?: string;
  color_mode?: string;
  search?: string;
}): Promise<StyleTemplatesListResponse> => studioApi.listStyleTemplates(params);

export const getStyleTemplate = (tplId: string) => studioApi.getStyleTemplate(tplId);

export const createStyleTemplate = (payload: Record<string, unknown>) =>
  studioApi.createStyleTemplate(payload);

export const updateStyleTemplate = (tplId: string, patch: Record<string, unknown>) =>
  studioApi.updateStyleTemplate(tplId, patch);

export const deleteStyleTemplate = (tplId: string) => studioApi.deleteStyleTemplate(tplId);

export const cloneStyleTemplate = (tplId: string, payload?: { name?: string; id?: string }) =>
  studioApi.cloneStyleTemplate(tplId, payload);

export const saveStyleTemplateFromProject = (
  projectId: string,
  payload?: { name?: string; category?: string; tagline?: string; tags?: string[] },
) => studioApi.saveStyleTemplateFromProject(projectId, payload);

export const applyStyleTemplateToProject = (
  tplId: string,
  payload: { project_id: string; recompile_prompts?: boolean; recompose?: boolean },
): Promise<StyleTemplateApplyResponse> => studioApi.applyStyleTemplateToProject(tplId, payload);

export function unwrapStyleTemplate(
  res: { ok?: boolean; template: StyleTemplate } | StyleTemplate,
): StyleTemplate {
  return 'template' in res && res.template ? res.template : (res as StyleTemplate);
}

export { studioApi };
