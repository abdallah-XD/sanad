import { BookOpen, Zap, Clock, X } from 'lucide-react';
import type { QueryResponse } from '../../types';

interface CitationPanelProps {
  isOpen: boolean;
  response: QueryResponse | null;
  onClose?: () => void;
}

export function CitationPanel({ isOpen, response, onClose }: CitationPanelProps) {
  if (!isOpen) return <div className="citation-panel collapsed" />;

  const confidenceLabel: Record<string, { label: string; badge: string }> = {
    high: { label: 'ثقة عالية', badge: 'badge-success' },
    medium: { label: 'ثقة متوسطة', badge: 'badge-warning' },
    low: { label: 'ثقة منخفضة', badge: 'badge-error' },
  };

  return (
    <aside className="citation-panel">
      <div className="sidebar-header">
        <h2 style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.5rem' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}>
          <BookOpen size={16} /> المصادر والتفاصيل
          </span>
          {onClose && (
            <button className="btn btn-ghost btn-icon mobile-close" onClick={onClose} aria-label="إغلاق المصادر" title="إغلاق">
              <X size={18} />
            </button>
          )}
        </h2>
      </div>

      <div style={{ padding: 'var(--space-3)' }}>
        {!response ? (
          <div style={{ textAlign: 'center', padding: '2rem 1rem', color: 'var(--color-text-muted)', fontSize: 'var(--font-size-sm)' }}>
            اختر رسالة لعرض المصادر والتفاصيل
          </div>
        ) : (
          <>
            {/* Confidence & Warning */}
            <div style={{ marginBottom: 'var(--space-4)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
                <span className={`badge ${confidenceLabel[response.confidence]?.badge ?? 'badge-info'}`}>
                  {confidenceLabel[response.confidence]?.label ?? response.confidence}
                </span>
                {response.insufficient_information && (
                  <span className="badge badge-warning">المعلومات غير كافية</span>
                )}
              </div>
              {response.warning && (
                <div className="insufficient-warning" style={{ fontSize: 'var(--font-size-xs)' }}>
                  ⚠️ {response.warning}
                </div>
              )}
            </div>

            {/* Citations */}
            {response.citations.length > 0 && (
              <div style={{ marginBottom: 'var(--space-4)' }}>
                <h3 style={{ fontSize: 'var(--font-size-sm)', fontWeight: 600, marginBottom: 'var(--space-3)', color: 'var(--color-text-secondary)' }}>
                  الإسنادات (<bdi>{response.citations.length}</bdi>)
                </h3>
                {response.citations.map((c, i) => (
                  <div key={i} className="source-card">
                    <div className="source-card-header">
                      <BookOpen size={12} />
                      <span dir="auto"><bdi>{c.document_name}</bdi></span>
                      <span style={{ marginInlineStart: 'auto', color: 'var(--color-text-tertiary)' }}>
                        صفحة <bdi>{c.page_number}</bdi>
                      </span>
                    </div>
                    {c.section_heading && (
                      <div dir="auto" style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-text-tertiary)', marginBottom: 'var(--space-2)' }}>
                        § <bdi>{c.section_heading}</bdi>
                      </div>
                    )}
                    {c.quoted_snippet && (
                      <div className="source-card-snippet" dir="auto">
                        "{c.quoted_snippet.slice(0, 500)}{c.quoted_snippet.length > 500 ? '…' : ''}"
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Used Chunks */}
            {response.used_chunks.length > 0 && (
              <div style={{ marginBottom: 'var(--space-4)' }}>
                <h3 style={{ fontSize: 'var(--font-size-sm)', fontWeight: 600, marginBottom: 'var(--space-3)', color: 'var(--color-text-secondary)' }}>
                  أجزاء الإثبات المستخرجة (<bdi>{response.used_chunks.length}</bdi>)
                </h3>
                {response.used_chunks.map((chunk, i) => (
                  <div key={i} className="source-card">
                    <div className="source-card-header">
                      <Zap size={12} />
                      <span dir="auto"><bdi>{chunk.document_name}</bdi>، ص.<bdi>{chunk.page_number}</bdi></span>
                      <span style={{ marginInlineStart: 'auto', fontSize: 'var(--font-size-xs)', color: 'var(--color-text-tertiary)' }} dir="ltr">
                        درجة الصلة: <bdi>{chunk.relevance_score.toFixed(3)}</bdi>
                      </span>
                    </div>
                    <div className="source-card-snippet" dir="auto">{chunk.text_preview}</div>
                  </div>
                ))}
              </div>
            )}

            {/* Retrieval Debug */}
            {response.retrieval_debug && (
              <div>
                <h3 style={{ fontSize: 'var(--font-size-sm)', fontWeight: 600, marginBottom: 'var(--space-3)', color: 'var(--color-text-secondary)' }}>
                  تفاصيل الاسترجاع البرمجية
                </h3>
                <div className="card" style={{ fontSize: 'var(--font-size-xs)', padding: 'var(--space-3)' }}>
                  <div style={{ display: 'grid', gap: '0.375rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--color-text-tertiary)' }}>نتائج البحث الدلالي (Dense)</span>
                      <span dir="ltr"><bdi>{response.retrieval_debug.dense_results_count}</bdi></span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--color-text-tertiary)' }}>نتائج البحث اللفظي (BM25)</span>
                      <span dir="ltr"><bdi>{response.retrieval_debug.sparse_results_count}</bdi></span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--color-text-tertiary)' }}>المرشحات المدمجة (Fusion)</span>
                      <span dir="ltr"><bdi>{response.retrieval_debug.fused_results_count}</bdi></span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--color-text-tertiary)' }}>بعد إعادة الترتيب (Reranking)</span>
                      <span dir="ltr"><bdi>{response.retrieval_debug.reranked_results_count}</bdi></span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--color-text-tertiary)' }}>أعلى درجة ترتيب</span>
                      <span dir="ltr"><bdi>{response.retrieval_debug.top_rerank_score.toFixed(3)}</bdi></span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', borderTop: '1px solid var(--color-glass-border)', paddingTop: '0.375rem', marginTop: '0.25rem' }}>
                      <span style={{ color: 'var(--color-text-tertiary)', display: 'flex', alignItems: 'center', gap: '4px' }}>
                        <Clock size={10} /> زمن الاسترجاع
                      </span>
                      <span dir="ltr"><bdi>{response.retrieval_debug.retrieval_time_ms.toFixed(0)}</bdi> ms</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: 'var(--color-text-tertiary)', display: 'flex', alignItems: 'center', gap: '4px' }}>
                        <Clock size={10} /> زمن التوليد
                      </span>
                      <span dir="ltr"><bdi>{response.retrieval_debug.generation_time_ms.toFixed(0)}</bdi> ms</span>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
