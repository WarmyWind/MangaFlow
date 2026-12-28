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

export { studioApi };
