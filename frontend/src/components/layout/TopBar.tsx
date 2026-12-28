import { PanelLeft, PanelRight, Settings } from 'lucide-react';
import type { HealthStatus } from '../../types';

interface TopBarProps {
  health: HealthStatus | null;
  onToggleSidebar: () => void;
  onToggleCitations: () => void;
  onOpenSettings: () => void;
}

export function TopBar({
  health,
  onToggleSidebar,
  onToggleCitations,
  onOpenSettings,
}: TopBarProps) {
  const statusClass = health
    ? health.status === 'healthy'
      ? 'healthy'
      : 'degraded'
    : 'offline';

  const statusLabel = health
    ? health.status === 'healthy'
      ? 'جميع الأنظمة تعمل'
      : 'يتطلب فحص مزود الذكاء الاصطناعي'
    : 'الخادم غير متصل';

  return (
    <header className="topbar">
      <button className="btn btn-ghost btn-icon" onClick={onToggleSidebar} title="تبديل الشريط الجانبي">
        <PanelLeft size={18} />
      </button>

      <div className="topbar-title">
        <img src="/logo.svg" alt="" className="topbar-logo" />
        <div className="topbar-title-text">
          <span className="topbar-name">مساعد المستندات</span>
          <span className="topbar-subtitle">إجابات من نص اللائحة، مع رقم المادة</span>
        </div>
      </div>

      <div className="topbar-actions">
        <div className="health-status" title={statusLabel}>
          <span className={`health-dot ${statusClass}`} />
          <span className="health-label">{statusLabel}</span>
        </div>

        <button className="btn btn-ghost btn-icon" onClick={onToggleCitations} title="تبديل لوحة المصادر">
          <PanelRight size={18} />
        </button>

        <button className="btn btn-ghost btn-icon" onClick={onOpenSettings} title="الإعدادات">
          <Settings size={18} />
        </button>
      </div>
    </header>
  );
}
