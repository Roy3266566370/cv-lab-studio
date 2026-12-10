import type { ComponentType } from 'react';

export type EngineTier = 'L1' | 'L2' | 'L3' | 'L1+L3' | 'L3+L1';

export interface PipelineStep {
  id: string;
  title: string;
  summary: string;
  formulaTitle?: string;
  formulaLatex?: string;
  formulaDesc?: string;
  pseudoCode?: string[];
  highlightLines?: number[];
  /** 导览模式下展示的通俗观察要点："本步看什么"（Phase 2 教学引导） */
  takeaway?: string;
  /** 这一步解决什么问题（Phase 2 教学引导） */
  problemSolved?: string;
  /** 本步输入→输出简要说明（Phase 2 教学引导） */
  ioSummary?: string;
}

export interface PixelProbeInfo {
  x: number;
  y: number;
  r: number;
  g: number;
  b: number;
  gray: number;
  extraLabel?: string;
}

export interface SampleImageItem {
  id: string;
  label: string;
  url: string;
  description?: string;
  width?: number;
  height?: number;
}

export interface NormalizedDetection {
  id: string | number;
  classId: number;
  className: string;
  score: number;
  /** 统一归一化为 [x1, y1, x2, y2] 像素坐标 */
  box_xyxy: [number, number, number, number];
  maskPixels?: number;
  polygon?: [number, number][];
}

export interface AlgorithmLabProps {
  initialView?: string;
  /** 专注模式：在章节视图下裁剪复用组件，只展示当前算法专属标题、流程图与步骤 */
  focusMode?: string;
}

export interface AlgorithmLabSpec {
  id: string;
  title: string;
  subtitle: string;
  engine: EngineTier;
  defaultDarkSlot?: boolean;
  tags: string[];
  component: ComponentType<AlgorithmLabProps>;
}

export interface ModuleSpec {
  id: string;
  code: string;
  chapter: string;
  title: string;
  shortTitle: string;
  description: string;
  engineSummary: string;
  tags: string[];
  isExtension?: boolean;
  labs: AlgorithmLabSpec[];
}

export interface ChapterLabEntry extends Pick<AlgorithmLabSpec, 'title' | 'subtitle' | 'engine' | 'tags' | 'component'> {
  entryId: string;
  labId: string;
  tabTitle?: string;
  initialView?: string;
  focusMode?: string;
}

export interface ChapterSpec {
  id: string;
  code: string;
  chapterLabel: string;
  title: string;
  shortTitle: string;
  accent: string;
  description: string;
  engineSummary: string;
  tags: string[];
  featured?: boolean;
  entries: ChapterLabEntry[];
}

export interface AssetManifest {
  generatedAt: string;
  sourceRoot: string;
  samples: SampleImageItem[];
  modules: Record<string, { status: 'ok' | 'partial' | 'fallback'; files: string[]; notes?: string[] }>;
  warnings: string[];
}
