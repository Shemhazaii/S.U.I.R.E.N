import { Suspense } from 'react';
import JobDetailClient from './client';

export default function JobDetailPage() {
  return (
    <Suspense fallback={<main className="p-4 text-sm">Memuat…</main>}>
      <JobDetailClient />
    </Suspense>
  );
}
