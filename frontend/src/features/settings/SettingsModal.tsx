import { X, Save, Loader, Check, Bot, Mic, MicOff, Volume2, Zap, Gauge } from 'lucide-react';
import { useEffect, useState } from 'react';
import { getSettings, updateSettings } from '../../services/api';
import type { AppSettings } from '../../types';
import toast from 'react-hot-toast';

interface SettingsModalProps {
  onClose: () => void;
}

const DETAIL_OPTIONS: { value: 'concise' | 'standard' | 'detailed'; label: string; desc: string }[] = [
  { value: 'concise', label: 'موجز', desc: 'إجابة مختصرة مباشرة' },
  { value: 'standard', label: 'متوازن', desc: 'الرد + المواد + الشرح' },
  { value: 'detailed', label: 'تفصيلي', desc: 'تحليل موسع مع الاستثناءات والإحالات' },
];

export function SettingsModal({ onClose }: SettingsModalProps) {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState<string | null>(null);

  useEffect(() => {
    getSettings().then(setSettings).catch(() => setError('تعذر تحميل الإعدادات من الخادم.'));
  }, []);

  const patch = <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => {
    if (!settings) return;
    setSettings({ ...settings, [key]: value });
    setSavedAt(null);
  };

  const save = async () => {
    if (!settings) return;
    setSaving(true);
    try {
      await updateSettings({
        generation_model: settings.generation_model,
        enable_reranker: settings.enable_reranker,
        enable_voice_input: settings.enable_voice_input,
        enable_voice_output: settings.enable_voice_output,
        low_resource_mode: settings.low_resource_mode,
        answer_detail: settings.answer_detail ?? 'standard',
        show_confidence: settings.show_confidence ?? true,
      });
      toast.success('تم حفظ الإعدادات وتطبيقها فوراً');
      setSavedAt(new Date().toLocaleTimeString('ar-EG'));
    } catch (err: any) {
      toast.error(err.message || 'فشل حفظ الإعدادات');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={(event) => event.target === event.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="settings-title" dir="rtl">
        <div className="modal-header">
          <h2 id="settings-title">⚙️ إعدادات النظام</h2>
          <button className="btn btn-ghost btn-icon" onClick={onClose} aria-label="إغلاق">
            <X size={18} />
          </button>
        </div>

        {error && <div className="error-message">{error}</div>}
        {!settings && !error && (
          <p style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            <Loader size={14} style={{ animation: 'spin 1s linear infinite' }} /> جارٍ التحميل...
          </p>
        )}

        {settings && (
          <>
            {/* ── Model ─────────────────────────────────────────── */}
            <section className="settings-section">
              <h3><Bot size={15} /> نموذج الذكاء الاصطناعي (OpenRouter)</h3>
              <label className="settings-field">
                <span>اسم الموديل</span>
                <input
                  type="text"
                  value={settings.generation_model}
                  onChange={(e) => patch('generation_model', e.target.value)}
                  placeholder="nvidia/nemotron-3-nano-30b-a3b:free"
                  spellCheck={false}
                />
              </label>
              <p className="settings-hint">
                اكتب أي موديل متاح على OpenRouter — التغيير يُطبَّق فوراً بدون إعادة تشغيل.
                لو الموديل فشل، النظام يجرّب بدائل تلقائياً.
              </p>
            </section>

            {/* ── Answer style ──────────────────────────────────── */}
            <section className="settings-section">
              <h3><Gauge size={15} /> مستوى تفصيل الإجابات</h3>
              <div className="segmented">
                {DETAIL_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    className={`segmented-item ${(settings.answer_detail ?? 'standard') === opt.value ? 'active' : ''}`}
                    onClick={() => patch('answer_detail', opt.value)}
                    type="button"
                  >
                    <b>{opt.label}</b>
                    <small>{opt.desc}</small>
                  </button>
                ))}
              </div>

              <label className="settings-toggle">
                <input
                  type="checkbox"
                  checked={settings.show_confidence ?? true}
                  onChange={(e) => patch('show_confidence', e.target.checked)}
                />
                <span>إظهار شارة مستوى الثقة أسفل الإجابة</span>
              </label>
            </section>

            {/* ── Voice ─────────────────────────────────────────── */}
            <section className="settings-section">
              <h3><Volume2 size={15} /> الصوت</h3>
              <label className="settings-toggle">
                <input
                  type="checkbox"
                  checked={settings.enable_voice_input}
                  onChange={(e) => patch('enable_voice_input', e.target.checked)}
                />
                <span><span style={{ display: 'inline-flex', verticalAlign: 'middle', marginInlineEnd: '0.25rem' }}>{settings.enable_voice_input ? <Mic size={13} /> : <MicOff size={13} />}</span> الإدخال الصوتي (تحدث بدلاً من الكتابة)</span>
              </label>
              <label className="settings-toggle">
                <input
                  type="checkbox"
                  checked={settings.enable_voice_output}
                  onChange={(e) => patch('enable_voice_output', e.target.checked)}
                />
                <span><Volume2 size={13} /> قراءة الإجابات صوتياً</span>
              </label>
            </section>

            {/* ── Performance ───────────────────────────────────── */}
            <section className="settings-section">
              <h3><Zap size={15} /> الأداء والذاكرة</h3>
              <label className="settings-toggle">
                <input
                  type="checkbox"
                  checked={settings.low_resource_mode}
                  onChange={(e) => {
                    patch('low_resource_mode', e.target.checked);
                    if (e.target.checked) patch('enable_reranker', false);
                  }}
                />
                <span>وضع توفير الموارد (أسرع وأخف على الأجهزة الضعيفة)</span>
              </label>
              <p className="settings-hint">
                إعادة ترتيب النتائج (Reranker) معطّلة حالياً — وهي الأفضل للنصوص العربية.
                {savedAt && <span style={{ color: 'var(--color-success)' }}> ✓ محفوظ {savedAt}</span>}
              </p>
            </section>

            {/* ── Actions ───────────────────────────────────────── */}
            <div className="modal-footer">
              <button className="btn btn-ghost" onClick={onClose}>إغلاق</button>
              <button className="btn btn-primary" onClick={save} disabled={saving}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.375rem' }}>
                  {saving ? <Loader size={14} style={{ animation: 'spin 1s linear infinite' }} /> : savedAt ? <Check size={14} /> : <Save size={14} />}
                  <span>{saving ? 'جارٍ الحفظ...' : 'حفظ وتطبيق'}</span>
                </span>
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
