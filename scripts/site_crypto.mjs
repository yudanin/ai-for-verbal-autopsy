#!/usr/bin/env node
// Encrypt or decrypt the run viewer's data with a code.
//
// It makes the same WebCrypto calls the viewer page makes in the browser: PBKDF2-SHA256 derives an
// AES-256-GCM key from the code. The code comes from the VA_SITE_CODE environment variable only,
// never from an argument or a file, so it does not appear in a command line or on disk.
//
//   VA_SITE_CODE=... node scripts/site_crypto.mjs encrypt < summary.json > data.enc
//   VA_SITE_CODE=... node scripts/site_crypto.mjs decrypt < data.enc > summary.json

import { webcrypto } from "node:crypto";

const FORMAT = "va-site-1";
const ITERATIONS = 600000;
const subtle = webcrypto.subtle;

const mode = process.argv[2];
const code = process.env.VA_SITE_CODE;
if (mode !== "encrypt" && mode !== "decrypt") {
  console.error("usage: site_crypto.mjs encrypt|decrypt (code in VA_SITE_CODE, data on stdin)");
  process.exit(2);
}
if (!code) {
  console.error("VA_SITE_CODE is not set");
  process.exit(2);
}

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const input = Buffer.concat(chunks);

async function deriveKey(salt, iterations) {
  const material = await subtle.importKey(
    "raw", new TextEncoder().encode(code), "PBKDF2", false, ["deriveKey"],
  );
  return subtle.deriveKey(
    { name: "PBKDF2", hash: "SHA-256", salt, iterations },
    material,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"],
  );
}

const toBase64 = (bytes) => Buffer.from(bytes).toString("base64");
const fromBase64 = (text) => new Uint8Array(Buffer.from(text, "base64"));

if (mode === "encrypt") {
  const salt = webcrypto.getRandomValues(new Uint8Array(16));
  const iv = webcrypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(salt, ITERATIONS);
  const ciphertext = await subtle.encrypt({ name: "AES-GCM", iv }, key, input);
  process.stdout.write(JSON.stringify({
    format: FORMAT,
    kdf: "PBKDF2",
    hash: "SHA-256",
    iterations: ITERATIONS,
    cipher: "AES-GCM",
    salt: toBase64(salt),
    iv: toBase64(iv),
    ciphertext: toBase64(ciphertext),
  }));
} else {
  let envelope;
  try {
    envelope = JSON.parse(input.toString("utf8"));
  } catch {
    console.error("the data is not an encrypted site file");
    process.exit(1);
  }
  if (envelope.format !== FORMAT) {
    console.error(`unknown format ${envelope.format}`);
    process.exit(1);
  }
  try {
    const key = await deriveKey(fromBase64(envelope.salt), envelope.iterations);
    const plain = await subtle.decrypt(
      { name: "AES-GCM", iv: fromBase64(envelope.iv) }, key, fromBase64(envelope.ciphertext),
    );
    process.stdout.write(Buffer.from(plain));
  } catch {
    console.error("wrong code, or the file was changed");
    process.exit(1);
  }
}
