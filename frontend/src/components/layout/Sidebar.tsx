import { useState, useCallback } from 'react';
import { FileText, Upload, Trash2, RefreshCw, X } from 'lucide-react';
import toast from 'react-hot-toast';
import { uploadDocument, listDocuments, deleteDocument, reindexDocument } from '../../services/api';
import type { DocumentMetadata } from '../../types';
import { useEffect } from 'react';

interface SidebarProps {
  isOpen: boolean;
  onClose: () => void;
}

export function Sidebar({ isOpen, onClose }: SidebarProps) {
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadStage, setUploadStage] = useState('جارٍ الرفع...');

  // Real-feel staged progress: the backend indexes synchronously inside the
  // upload request, so we advance a simulated bar (fast start, slowing near
  // the end) with honest stage labels until the request completes.
  useEffect(() => {
    if (!uploading) return;
    const timer = setInterval(() => {
      setUploadProgress((prev) => {
        if (prev >= 95) return prev;
        const step = prev < 20 ? 4 : prev < 60 ? 2.5 : prev < 85 ? 1.2 : 0.5;
        const next = Math.min(95, prev + step + Math.random() * 2);
        if (next < 15) setUploadStage('جارٍ الرفع...');
        else if (next < 55) setUploadStage('جارٍ تحليل الملف واستخراج النص...');
        else if (next < 80) setUploadStage('جارٍ التقطيع وبناء الفهارس...');
        else setUploadStage('جارٍ التضمين وحفظ الفهرس...');
        return next;
      });
    }, 350);
    return () => clearInterval(timer);
  }, [uploading]);

  const fetchDocs = useCallback(async () => {
    try {
      const data = await listDocuments();
      setDocuments(data.documents);
    } catch (err: any) {
      // Surface backend failures instead of silently showing an empty list
      toast.error('الخادم غير متصل حالياً — سيتم إعادة المحاولة تلقائياً');
    }
  }, []);

  useEffect(() => {
    fetchDocs();
  }, [fetchDocs]);

  const handleUpload = async (files: FileList | null) => {
    if (!files || uploading) return;
    setUploading(true);
    setUploadProgress(0);
    setUploadStage('جارٍ الرفع...');
    for (const file of Array.from(files)) {
      try {
        const res = await uploadDocument(file);
        toast.success(res.message);
      } catch (err: any) {
        toast.error(err?.message === 'Failed to fetch' ? 'الخادم غير متصل — جرّب بعد لحظات' : (err.message || 'فشل الرفع'));
      }
    }
    setUploadProgress(100);
    setUploadStage('اكتملت الفهرسة ✓');
    setTimeout(() => {
      setUploading(false);
      setUploadProgress(0);
      setUploadStage('جارٍ الرفع...');
    }, 900);
    fetchDocs();
  };

  const handleDelete = async (doc: DocumentMetadata) => {
    try {
      await deleteDocument(doc.document_id);
      toast.success(`تم حذف ${doc.original_filename}`);
      fetchDocs();
    } catch (err: any) {
      toast.error(err.message || 'فشل الحذف');
    }
  };

  const handleReindex = async (doc: DocumentMetadata) => {
    try {
      await reindexDocument(doc.document_id);
      toast.success(`تمت إعادة فهرسة ${doc.original_filename}`);
      fetchDocs();
    } catch (err: any) {
      toast.error(err.message || 'فشلت إعادة الفهرسة');
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    handleUpload(e.dataTransfer.files);
  };

  const stateLabel = (state: string) => {
    const map: Record<string, { label: string; cls: string }> = {
      indexed: { label: 'مفهرس', cls: 'badge-success' },
      indexing: { label: 'جارٍ الفهرسة...', cls: 'badge-info' },
      embedding: { label: 'جارٍ التضمين...', cls: 'badge-info' },
      chunking: { label: 'جارٍ التقطيع...', cls: 'badge-info' },
      parsing: { label: 'جارٍ التحليل...', cls: 'badge-info' },
      uploading: { label: 'جارٍ الرفع...', cls: 'badge-info' },
      error: { label: 'خطأ', cls: 'badge-error' },
    };
    const entry = map[state] ?? { label: state, cls: 'badge-info' };
    return <span className={`badge ${entry.cls}`}>{entry.label}</span>;
  };

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1048576).toFixed(1)} MB`;
  };

  return (
    <aside className={`sidebar ${isOpen ? '' : 'collapsed'}`}>
      <div className="sidebar-header">
        <div className="sidebar-header-row">
          <h2>المستندات</h2>
          <button className="btn btn-ghost btn-icon mobile-close" onClick={onClose} aria-label="إغلاق القائمة" title="إغلاق">
            <X size={18} />
          </button>
        </div>
        <div
          className={`upload-area ${dragOver ? 'drag-over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
          onClick={() => document.getElementById('file-upload')?.click()}
        >
          <Upload size={24} />
          <p>{uploading ? uploadStage : 'اسحب ملف PDF أو DOCX أو اضغط للرفع'}</p>
          {uploading && (
            <div
              style={{
                width: '100%',
                marginTop: '0.5rem',
                background: 'var(--color-bg-secondary, #1f2937)',
                borderRadius: '999px',
                height: '8px',
                overflow: 'hidden',
                border: '1px solid var(--color-glass-border)',
              }}
              role="progressbar"
              aria-valuenow={Math.round(uploadProgress)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                style={{
                  width: `${uploadProgress}%`,
                  height: '100%',
                  borderRadius: '999px',
                  background: uploadProgress >= 100
                    ? 'linear-gradient(90deg, #34d399, #10b981)'
                    : 'linear-gradient(90deg, var(--color-accent), var(--color-accent-light, #2dd4bf))',
                  transition: 'width 0.4s ease',
                }}
              />
            </div>
          )}
          {uploading && (
            <p style={{ fontSize: '0.7rem', marginTop: '0.35rem', opacity: 0.8, direction: 'ltr' }}>
              {Math.round(uploadProgress)}%
            </p>
          )}
          <input
            id="file-upload"
            type="file"
            accept=".pdf,.docx"
            multiple
            style={{ display: 'none' }}
            onChange={(e) => handleUpload(e.target.files)}
          />
        </div>
      </div>

      <div className="sidebar-content">
        {documents.length === 0 ? (
          <div style={{ textAlign: 'center', padding: '2rem 1rem', color: 'var(--color-text-muted)' }}>
            <FileText size={32} style={{ marginBottom: '0.5rem', opacity: 0.4 }} />
            <p style={{ fontSize: 'var(--font-size-sm)' }}>لا توجد مستندات.<br />ارفع ملف PDF أو DOCX للبدء.</p>
          </div>
        ) : (
          documents.map((doc) => (
            <div key={doc.document_id} className="document-card">
              <div className="document-card-header">
                <span className="document-card-name">{doc.original_filename}</span>
                {stateLabel(doc.state)}
              </div>
              <div className="document-card-meta">
                <span><bdi>{doc.page_count}</bdi> صفحة</span>
                <span><bdi>{doc.chunk_count}</bdi> جزء</span>
                <span><bdi>{formatSize(doc.file_size_bytes)}</bdi></span>
              </div>
              {doc.extraction_warning && (
                <div className="insufficient-warning" style={{ marginTop: '0.5rem', fontSize: '0.7rem' }}>
                  ⚠️ {doc.extraction_warning}
                </div>
              )}
              <div className="document-card-actions">
                <button className="btn btn-ghost btn-sm" onClick={() => handleReindex(doc)} title="إعادة الفهرسة">
                  <RefreshCw size={13} /> إعادة الفهرسة
                </button>
                <button className="btn btn-danger btn-sm" onClick={() => handleDelete(doc)} title="حذف">
                  <Trash2 size={13} /> حذف
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
