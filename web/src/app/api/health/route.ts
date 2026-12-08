import { NextResponse } from 'next/server';
import net from 'net';

const API = process.env.TRANSLATION_API || 'http://localhost:8082';
const ENGINE_WS = process.env.ENGINE_WS || 'ws://localhost:30790';
const TRANSLATOR = process.env.TRANSLATOR_URL || 'http://localhost:8180';

function hostPort(url: string): { host: string; port: number } {
  const u = new URL(url);
  return { host: u.hostname, port: Number(u.port || (u.protocol === 'https:' ? 443 : 80)) };
}

function tcpOpen(url: string, timeoutMs = 1500): Promise<boolean> {
  const { host, port } = hostPort(url);
  return new Promise((resolve) => {
    const sock = new net.Socket();
    const done = (v: boolean) => {
      sock.destroy();
      resolve(v);
    };
    sock.setTimeout(timeoutMs);
    sock.once('connect', () => done(true));
    sock.once('timeout', () => done(false));
    sock.once('error', () => done(false));
    sock.connect(port, host);
  });
}

async function httpOk(url: string, timeoutMs = 2000): Promise<boolean> {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs), cache: 'no-store' });
    return res.ok;
  } catch {
    return false;
  }
}

export async function GET() {
  const [api, engine, translator] = await Promise.all([
    tcpOpen(API),
    tcpOpen(ENGINE_WS),
    httpOk(`${TRANSLATOR}/health`),
  ]);
  return NextResponse.json({ api, engine, translator }, { headers: { 'cache-control': 'no-store' } });
}
