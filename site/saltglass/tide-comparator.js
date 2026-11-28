// Only opened from the tide bench. The posted text stays in the worker.
import {extract, install_table} from './engine/pkg/saltglass_reader.js?v=contact1';

const loaded = new Map();

async function verified(bytes, table) {
  if (bytes.byteLength !== table.bytes) return false;
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, value => value.toString(16).padStart(2, '0')).join('') === table.sha256;
}

async function fit(id, release, table, status) {
  if (loaded.has(id)) return 'worker memory';
  const url = 'https://huggingface.co/' + release.repository + '/resolve/' + release.revision + '/' + table.path;
  let cache, cached;
  try {
    cache = await caches.open('saltglass-classical-v1');
    cached = await cache.match(url);
  } catch {}
  let bytes, source;
  if (cached) {
    const candidate = new Uint8Array(await cached.arrayBuffer());
    if (await verified(candidate, table)) {
      bytes = candidate;
      source = 'verified browser cache';
    } else {
      try { await cache.delete(url); } catch {}
    }
  }
  if (!bytes) {
    status('Receiving ' + table.name + ' table · ' + table.bytes.toLocaleString() + ' bytes…');
    const response = await fetch(url, {cache:'no-store'});
    if (!response.ok) throw new Error('Could not receive the ' + table.name + ' table. Try the pull again.');
    bytes = new Uint8Array(await response.arrayBuffer());
    if (!await verified(bytes, table)) throw new Error(table.name + ' table failed its checksum. Try the pull again.');
    try { await cache?.put(url, new Response(bytes)); } catch {}
    source = 'verified download';
  }
  install_table(id, bytes);
  loaded.set(id, true);
  return source;
}

let release;
export async function compareTides(text, status) {
  if (!text.trim()) throw new Error('Write a tide notice before pulling the tape.');
  if (!release) {
    const response = await fetch(new URL('./model-weights.json?v=contact1', import.meta.url));
    if (!response.ok) throw new Error('Could not read the comparator cartridge record.');
    release = (await response.json()).classical;
  }
  const readings = [];
  for (const [id, table] of Object.entries(release.tables)) {
    const source = await fit(id, release, table, status);
    const start = performance.now();
    const entities = JSON.parse(extract(text, id, false));
    readings.push({reader:id, name:table.name, entities, inference_ms:performance.now()-start,
      path:table.path, bytes:table.bytes, sha256:table.sha256, source});
  }
  return {experiment:'tide', repository:release.repository, revision:release.revision, readings};
}
