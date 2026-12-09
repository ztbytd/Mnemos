// 后端连接失败的错误态: 图标 + 标题 + 说明 + 重试按钮
// 用于列表/详情等页面加载失败时, 替代干巴巴的文字提示。
export default function ConnectionError({ onRetry }: { onRetry?: () => void }) {
  return (
    <div className="flex flex-col items-center justify-center py-16 px-4 text-center">
      {/* 断开的插头图标 */}
      <div className="w-16 h-16 rounded-full bg-red-50 flex items-center justify-center mb-5">
        <svg
          className="w-7 h-7 text-red-400"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M18.36 6.64a9 9 0 1 1-12.73 0" />
          <line x1="12" y1="2" x2="12" y2="12" />
        </svg>
      </div>

      <h3 className="text-lg font-bold text-slate-800 mb-2">无法连接到后端服务</h3>
      <p className="text-sm text-slate-400 max-w-sm mb-6 leading-relaxed">
        服务可能尚未启动，或数据库连接异常。请检查后端进程状态后重试。
      </p>

      {onRetry && (
        <button
          onClick={onRetry}
          className="flex items-center gap-2 px-4 py-2 border border-slate-200 rounded-lg text-sm text-slate-700 hover:bg-slate-50 transition-colors"
        >
          <svg
            className="w-4 h-4"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M23 4v6h-6" />
            <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
          </svg>
          重试连接
        </button>
      )}
    </div>
  );
}
