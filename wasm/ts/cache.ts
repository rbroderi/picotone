/**
 * Model file fetching through Cache Storage, shared by the WebAssembly worker (`worker.js`) and the WebGPU
 * worker (`gpu-worker.js`): both keep the files in the same bucket under the same URLs.
 */

/** Opens the bucket `name`, or null when `name` is null or Cache Storage is unavailable (no secure context). */
export async function openCache(name: string | null): Promise<Cache | null> {
  const storage = (globalThis as { caches?: CacheStorage }).caches;
  if (name === null || storage === undefined) {
    return null;
  }
  try {
    return await storage.open(name);
  } catch {
    return null;
  }
}

/**
 * The response for `url`: from `cache` when it holds one (`fromCache`), else fetched and stored there.
 * Throws on an HTTP error. `fetcher` is the network fetch to use (default the global `fetch`).
 */
export async function cachedResponse(
  url: string,
  cache: Cache | null,
  fetcher: (url: string) => Promise<Response> = (u) => fetch(u),
): Promise<{ response: Response; fromCache: boolean }> {
  const cached = cache === null ? undefined : await cache.match(url);
  const fromCache = cached !== undefined;
  const response = cached ?? (await fetcher(url));
  if (!response.ok) {
    throw new Error(`fetching ${url} failed: HTTP ${response.status}`);
  }
  if (!fromCache && cache !== null) {
    await cache.put(url, response.clone());
  }
  return { response, fromCache };
}

/** Fetches `url`, reporting progress, through Cache Storage when available. */
export async function fetchBytes(
  url: string,
  cache: Cache | null,
  onProgress: (loaded: number, total: number) => void,
): Promise<{ bytes: Uint8Array; fetched: number; fromCache: boolean }> {
  const { response, fromCache } = await cachedResponse(url, cache);
  const total = Number(response.headers.get("content-length") ?? 0);
  const body = response.body;
  if (body === null) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    onProgress(bytes.length, bytes.length);
    return { bytes, fetched: fromCache ? 0 : bytes.length, fromCache };
  }
  // Read straight into one buffer of the announced size, so the file is held
  // once rather than as parts plus their concatenation. (A compressed
  // response announces less than it holds; the buffer then grows.)
  const reader = body.getReader();
  let bytes = new Uint8Array(total > 0 ? total : 1 << 20);
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    if (loaded + value.length > bytes.length) {
      const grown = new Uint8Array(Math.max(2 * bytes.length, loaded + value.length));
      grown.set(bytes.subarray(0, loaded));
      bytes = grown;
    }
    bytes.set(value, loaded);
    loaded += value.length;
    onProgress(loaded, total);
  }
  if (loaded < bytes.length) {
    bytes = bytes.slice(0, loaded);
  }
  return { bytes, fetched: fromCache ? 0 : loaded, fromCache };
}
