// A minimal ZIP writer for EPUB packages: the mimetype entry must come first and uncompressed, and a fixed timestamp keeps
// the same input giving the same bytes. No ZIP64: books stay far below 4 GiB and 65,535 files.
import { crc32, deflateRawSync } from 'node:zlib';

const TIME = 0, DATE = (2026 - 1980) << 9 | 1 << 5 | 1; // 2026-01-01 00:00
const UTF8 = 0x0800;

/** @param {{ name: string, data: Buffer | string, store?: boolean }[]} files */
export function zip(files) {
  const parts = [], central = [];
  let offset = 0;
  for (const { name, data, store } of files) {
    const raw = Buffer.from(data), file = Buffer.from(name), body = store ? raw : deflateRawSync(raw, { level: 9 });
    const meta = Buffer.alloc(26);
    meta.writeUInt16LE(20, 0); meta.writeUInt16LE(UTF8, 2); meta.writeUInt16LE(store ? 0 : 8, 4);
    meta.writeUInt16LE(TIME, 6); meta.writeUInt16LE(DATE, 8); meta.writeUInt32LE(crc32(raw), 10);
    meta.writeUInt32LE(body.length, 14); meta.writeUInt32LE(raw.length, 18); meta.writeUInt16LE(file.length, 22);
    parts.push(Buffer.from('PK\x03\x04'), meta, file, body);
    const tail = Buffer.alloc(14);
    tail.writeUInt32LE(offset, 10);
    central.push(Buffer.from('PK\x01\x02'), Buffer.from([20, 0]), meta, tail, file);
    offset += 4 + meta.length + file.length + body.length;
  }
  const directory = Buffer.concat(central), end = Buffer.alloc(22);
  end.write('PK\x05\x06', 'latin1');
  end.writeUInt16LE(files.length, 8); end.writeUInt16LE(files.length, 10);
  end.writeUInt32LE(directory.length, 12); end.writeUInt32LE(offset, 16);
  return Buffer.concat([...parts, directory, end]);
}
