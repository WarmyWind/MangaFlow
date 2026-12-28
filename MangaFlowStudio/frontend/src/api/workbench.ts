import { studioApi } from './client';
import type {
  CommercialPolishRequest,
  CommercialPolishResponse,
  HarmonizeSceneToneRequest,
  HarmonizeSceneToneResponse,
  StyleCoherenceAuditResponse,
  StyleLockResponse,
  StyleLockUpdateRequest,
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

export { studioApi };
