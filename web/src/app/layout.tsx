import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import './globals.css';

export const metadata: Metadata = {
  title: 'MedThread — Medication timeline & conflict checker',
  description:
    'Paste discharge notes and a medication list. MedThread builds a dated timeline and flags conflicts, citing the sentence behind every flag.',
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
