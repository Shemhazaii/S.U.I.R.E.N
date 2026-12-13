import { NextRequest } from 'next/server';

const BASE = process.env.TRANSLATION_API || 'http://localhost:8082';

async function proxy(
  req: NextRequest,
  ctx: { params: Promise<{ path: string[] }> },
  method: string
) {
  const { path } = await ctx.params;
  const url =
    BASE.replace(/\/$/, '') + '/api/v1/' + path.map(encodeURIComponentPath).join('/') +
    (req.nextUrl.search || '');

  const init: RequestInit = { method, redirect: 'manual', headers: {} };
  if (method !== 'GET') {
    const ct = req.headers.get('content-type');
    if (ct) (init.headers as Record<string, string>)['content-type'] = ct;
    (init as RequestInit & { duplex: 'half' }).duplex = 'half';
    init.body = req.body as unknown as BodyInit;
  }

  let upstream: Response;
  try {
    upstream = await fetch(url, init);
  } catch (e) {
    return Response.json(
      { error: 'Gagal menghubungi translation-service: ' + String(e) },
      { status: 502 }
    );
  }

  const headers = new Headers();
  upstream.headers.forEach((value, key) => {
    const k = key.toLowerCase();
    if (['content-type', 'content-length', 'content-disposition'].includes(k)) {
      headers.set(key, value);
    }
  });
  return new Response(upstream.body, { status: upstream.status, headers });
}

// keep slashes inside a single path segment (e.g. pages/translated/1.png)
function encodeURIComponentPath(seg: string): string {
  return seg
    .split('/')
    .map((s) => encodeURIComponent(s))
    .join('/');
}

export async function GET(
  req: NextRequest,
  ctx: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, ctx, 'GET');
}

export async function POST(
  req: NextRequest,
  ctx: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, ctx, 'POST');
}

export async function PUT(
  req: NextRequest,
  ctx: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, ctx, 'PUT');
}

export async function DELETE(
  req: NextRequest,
  ctx: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, ctx, 'DELETE');
}
