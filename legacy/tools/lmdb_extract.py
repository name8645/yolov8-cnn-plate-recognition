"""从 LMDB 文件中直接抽取 key/value（不依赖 lmdb 包）。

针对本数据集（PaddleOCR 风格，图片以小溢出页存储）实现：
  page header 16B: pgno(u64) pad(u16) flags(u16) lower(u16) upper(u16)
  leaf 页 flags = 0x02；节点指针表从 offset 16 开始，每 2 字节一个页内偏移
  node 8B: mn_lo(u16) mn_hi(u16) mn_flags(u16) mn_ksize(u16)
      紧跟 header 的是 key（长 ksize 字节）
      mn_flags & 0x01 (F_BIGDATA) 时，key 之后是一个 u64 溢出页号
  溢出页 flags = 0x04，数据从页内 offset 16 开始，按 JPEG EOI 截断
"""
import struct
import sys

PAGEHDRSZ = 16
P_LEAF = 0x02
P_OVERFLOW = 0x04
P_META = 0x08
F_BIGDATA = 0x01
JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def guess_pagesize(data):
    for ps in (4096, 8192, 16384, 1024, 32768, 65536):
        if len(data) % ps or len(data) < ps * 3:
            continue
        if struct.unpack_from("<H", data, ps + 10)[0] & P_META:
            return ps
    return 4096


def read_overflow(data, pgno, ps, maxpages=64):
    out = bytearray()
    for _ in range(maxpages):
        off = pgno * ps
        if off + PAGEHDRSZ >= len(data):
            break
        out += data[off + PAGEHDRSZ: off + ps]
        e = out.find(JPEG_EOI)
        if e >= 0:
            return bytes(out[: e + 2])
        pgno += 1
    e = out.find(JPEG_EOI)
    return bytes(out[: e + 2]) if e >= 0 else bytes(out)


def iter_pairs(data, pagesize=None):
    ps = pagesize or guess_pagesize(data)
    for pgno in range(2, len(data) // ps):
        off = pgno * ps
        flags = struct.unpack_from("<H", data, off + 10)[0]
        if flags & P_META or flags & P_OVERFLOW or not (flags & P_LEAF):
            continue
        lower = struct.unpack_from("<H", data, off + 12)[0]
        if not (PAGEHDRSZ <= lower <= ps):
            continue
        for ptr in range(PAGEHDRSZ, lower, 2):
            node_off = struct.unpack_from("<H", data, off + ptr)[0]
            node = off + node_off
            if node_off < PAGEHDRSZ or node + 8 > off + ps:
                continue
            lo, hi, nflags, ksize = struct.unpack_from("<HHHH", data, node)
            if not (0 < ksize < 200) or node + 8 + ksize > len(data):
                continue
            key = bytes(data[node + 8: node + 8 + ksize])
            if nflags & F_BIGDATA:
                p = node + 8 + ksize
                if p + 8 > len(data):
                    continue
                pg = struct.unpack_from("<Q", data, p)[0]
                val = read_overflow(data, pg, ps)
            else:
                val = bytes(data[node + 8 + ksize: node + 8 + ksize + max(0, lo - 8 - ksize)])
            if key and val:
                yield key, val


def load(path):
    with open(path, "rb") as f:
        return f.read()


if __name__ == "__main__":
    data = load(sys.argv[1])
    ps = guess_pagesize(data)
    n = jpg = 0
    samples = []
    for k, v in iter_pairs(data, ps):
        n += 1
        if v[:2] == JPEG_SOI:
            jpg += 1
            if len(samples) < 3:
                samples.append((k, len(v)))
    print("size=%d pagesize=%d pairs=%d jpeg=%d" % (len(data), ps, n, jpg))
    for s in samples:
        print("  ", s)
