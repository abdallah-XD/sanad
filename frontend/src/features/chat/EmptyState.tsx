import { Search, Mic, Scale, FileText, ClipboardList, Building2, FileSignature, Coins, KeySquare } from 'lucide-react';

interface EmptyStateProps {
  onSelectSuggestion?: (question: string) => void;
}

const SUGGESTED_QUESTIONS = [
  {
    icon: <ClipboardList size={20} strokeWidth={1.5} />,
    category: 'المشتريات',
    question: 'ما الحالات التي يجوز فيها الشراء بالأمر المباشر؟',
  },
  {
    icon: <Scale size={20} strokeWidth={1.5} />,
    category: 'الموردون',
    question: 'ما شروط القيد في سجل الموردين؟',
  },
  {
    icon: <Building2 size={20} strokeWidth={1.5} />,
    category: 'المناقصات',
    question: 'ما أقل مدة لتقديم العروض في المناقصة العامة؟',
  },
  {
    icon: <FileSignature size={20} strokeWidth={1.5} />,
    category: 'العقود',
    question: 'ما نسبة الضمان النهائي؟',
  },
  {
    icon: <Coins size={20} strokeWidth={1.5} />,
    category: 'المخزون',
    question: 'كيف تُباع الأصناف الراكدة؟',
  },
  {
    icon: <KeySquare size={20} strokeWidth={1.5} />,
    category: 'نص مادة',
    question: 'اشرح المادة 21',
  },
];

const FEATURES = [
  { icon: <Search size={13} />, label: 'بحث في نص المستند' },
  { icon: <Scale size={13} />, label: 'رقم المادة مع كل إجابة' },
  { icon: <FileText size={13} />, label: 'ملفات PDF وWord' },
  { icon: <Mic size={13} />, label: 'سؤال بالصوت' },
];

export function EmptyState({ onSelectSuggestion }: EmptyStateProps) {
  return (
    <div className="empty-state empty-hero">
      {/* Header */}
      <div className="empty-header">
        <div className="empty-logo">
          <img src="/logo.svg" alt="" />
        </div>
        <h2 className="empty-title">مساعد اللوائح والمستندات العربية</h2>
        <p className="empty-desc">
          اسأل عن اللائحة التجريبية الموجودة، أو ارفع ملف PDF أو Word وابدأ منه. كل إجابة تأتي من نص المستند.
        </p>
      </div>

      {/* Feature pills */}
      <div className="feature-pills">
        {FEATURES.map((f, i) => (
          <div key={i} className="feature-pill">
            {f.icon}
            <span>{f.label}</span>
          </div>
        ))}
      </div>

      {/* Suggested questions */}
      <div className="suggestions-block">
        <h3 className="suggestions-divider">
          <span className="divider-line" />
          <span>أسئلة مقترحة للبدء</span>
          <span className="divider-line" />
        </h3>

        <div className="suggestion-grid">
          {SUGGESTED_QUESTIONS.map((item, idx) => (
            <button
              key={idx}
              className="suggestion-card"
              onClick={() => onSelectSuggestion?.(item.question)}
            >
              <div className="suggestion-card-top">
                <div className="suggestion-icon">{item.icon}</div>
                <span className="suggestion-category">{item.category}</span>
              </div>
              <p className="suggestion-question">{item.question}</p>
            </button>
          ))}
        </div>
      </div>

      {/* Bottom hint */}
      <p className="empty-hint">
        💡 يمكنك السؤال بالفصحى أو العامية المصرية — النظام يفهم الاثنين
      </p>
    </div>
  );
}
