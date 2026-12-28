import { useState, useEffect } from 'react';
import { AccessTokenGate } from './components/auth/AccessTokenGate';
import { Toaster } from 'react-hot-toast';
import { Sidebar } from './components/layout/Sidebar';
import { TopBar } from './components/layout/TopBar';
import { ChatPanel } from './features/chat/ChatPanel';
import { CitationPanel } from './features/citations/CitationPanel';
import { SettingsModal } from './features/settings/SettingsModal';
import { useHealth } from './hooks/useHealth';
import { useChatStore } from './stores/chat-store';

function useIsMobile() {
  const [isMobile, setIsMobile] = useState(
    () => typeof window !== 'undefined' && window.innerWidth < 1024
  );
  useEffect(() => {
    const onResize = () => setIsMobile(window.innerWidth < 1024);
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);
  return isMobile;
}

export default function App() {
  const isMobile = useIsMobile();
  // Desktop: panels open by default. Mobile: closed — they are full overlays.
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= 1024);
  const [citationsOpen, setCitationsOpen] = useState(() => window.innerWidth >= 1024);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const { health } = useHealth();
  const selectedMessageId = useChatStore((s) => s.selectedMessageId);
  const messages = useChatStore((s) => s.messages);

  // Lock background scroll while an overlay panel is open on mobile
  useEffect(() => {
    document.body.classList.toggle('no-scroll', isMobile && (sidebarOpen || citationsOpen));
    return () => document.body.classList.remove('no-scroll');
  }, [isMobile, sidebarOpen, citationsOpen]);

  const selectedMessage = messages.find((m) => m.id === selectedMessageId);
  const selectedResponse = selectedMessage?.response ?? null;

  return (
      <AccessTokenGate>
    <>
      <Toaster
        position={isMobile ? 'top-center' : 'top-right'}
        toastOptions={{
          style: {
            background: '#232738',
            color: '#e8eaf0',
            border: '1px solid rgba(255,255,255,0.06)',
            fontSize: '0.8125rem',
          },
        }}
      />
      <div className="app-layout">
        <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />
        <div className="main-area">
          <TopBar
            health={health}
            onToggleSidebar={() => {
              setSidebarOpen(!sidebarOpen);
              if (!sidebarOpen && isMobile) setCitationsOpen(false);
            }}
            onToggleCitations={() => {
              setCitationsOpen(!citationsOpen);
              if (!citationsOpen && isMobile) setSidebarOpen(false);
            }}
            onOpenSettings={() => setSettingsOpen(true)}
          />
          <div className="content-area">
            <ChatPanel />
            <CitationPanel
              isOpen={citationsOpen}
              response={selectedResponse}
              onClose={() => setCitationsOpen(false)}
            />
          </div>
        </div>
      </div>
      {/* Mobile: dim backdrop behind overlay panels — tap to dismiss */}
      {isMobile && (sidebarOpen || citationsOpen) && (
        <div
          className="mobile-backdrop"
          onClick={() => {
            setSidebarOpen(false);
            setCitationsOpen(false);
          }}
        />
      )}
      {settingsOpen && <SettingsModal onClose={() => setSettingsOpen(false)} />}
    </>
      </AccessTokenGate>
  );
}
