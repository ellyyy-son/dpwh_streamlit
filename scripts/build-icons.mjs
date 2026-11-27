/**
 * Render app/icon.svg into app/favicon.ico (16/32/48 px) and app/apple-icon.png (180 px).
 *   node scripts/build-icons.mjs
 */
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const svg = readFileSync(join(ROOT, "app", "icon.svg"));

const png = (size) => sharp(svg, { density: 384 }).resize(size, size).png().toBuffer();

// ICO container with embedded PNGs (supported by every current browser)
const sizes = [16, 32, 48];
const images = await Promise.all(sizes.map(png));
const header = Buffer.alloc(6);
header.writeUInt16LE(0, 0); // reserved
header.writeUInt16LE(1, 2); // type: icon
header.writeUInt16LE(images.length, 4);
const entries = [];
let offset = 6 + 16 * images.length;
images.forEach((img, i) => {
  const e = Buffer.alloc(16);
  e.writeUInt8(sizes[i], 0); // width
  e.writeUInt8(sizes[i], 1); // height
  e.writeUInt8(0, 2); // palette
  e.writeUInt8(0, 3); // reserved
  e.writeUInt16LE(1, 4); // colour planes
  e.writeUInt16LE(32, 6); // bits per pixel
  e.writeUInt32LE(img.length, 8);
  e.writeUInt32LE(offset, 12);
  offset += img.length;
  entries.push(e);
});
writeFileSync(join(ROOT, "app", "favicon.ico"), Buffer.concat([header, ...entries, ...images]));

// Apple touch icon: opaque, full-bleed (iOS rounds the corners itself)
const apple = await sharp({ create: { width: 180, height: 180, channels: 4, background: "#101216" } })
  .composite([{ input: await png(180) }])
  .flatten({ background: "#101216" })
  .png()
  .toBuffer();
writeFileSync(join(ROOT, "app", "apple-icon.png"), apple);

console.log("wrote app/favicon.ico and app/apple-icon.png");
