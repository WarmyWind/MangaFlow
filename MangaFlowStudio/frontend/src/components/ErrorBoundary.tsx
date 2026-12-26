import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class StudioErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, errorMessage: error?.message || '未知界面渲染异常' };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error('[MangaFlowStudio ErrorBoundary]', error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="h-screen w-screen bg-studio-app text-studio-text flex items-center justify-center p-6">
          <div className="max-w-md w-full rounded-2xl bg-studio-panel border border-studio-borderStrong p-6 text-center shadow-float space-y-3">
            <div className="w-12 h-12 mx-auto rounded-xl studio-badge-rose flex items-center justify-center">
              <AlertTriangle className="w-6 h-6" />
            </div>
            <h2 className="text-base font-semibold text-studio-text">工作台视图遇到意外错误</h2>
            <p className="text-xs text-studio-secondary font-mono break-all">
              {this.state.errorMessage}
            </p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, errorMessage: '' })}
              className="h-9 px-4 mx-auto rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>恢复工作区</span>
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
