import type { ReactNode } from 'react';

interface StatusNoticeProps {
  tone: 'info' | 'success' | 'error';
  children: ReactNode;
}

export function StatusNotice({ tone, children }: StatusNoticeProps) {
  const isError = tone === 'error';
  return (
    <p
      className={`notice notice-${tone}`}
      role={isError ? 'alert' : 'status'}
      aria-live={isError ? 'assertive' : 'polite'}
    >
      {children}
    </p>
  );
}
