"""Read-only access to a large remote ZIP via HTTP range requests."""
import io, os, sys, urllib.request, zipfile

class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.size, self.block = url, 0, None, block
        r = urllib.request.Request(url, method='HEAD',
                                   headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(r, timeout=60) as f:
            self.size = int(f.headers['Content-Length'])
            self.final = f.geturl()
        self._cache = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        else: self.pos = self.size + off
        return self.pos

    def _fetch(self, start, end):
        key = start // self.block
        if key in self._cache: return self._cache[key]
        s = key * self.block
        e = min(s + self.block, self.size) - 1
        req = urllib.request.Request(self.final, headers={
            'Range': f'bytes={s}-{e}', 'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=120) as f:
            buf = f.read()
        assert len(buf) == e - s + 1, (len(buf), e - s + 1)
        self._cache = {key: buf}
        return buf

    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0: return b''
        out = bytearray()
        while len(out) < n:
            blk = self._fetch(self.pos, self.pos + n)
            off = self.pos % self.block
            take = min(n - len(out), len(blk) - off)
            out += blk[off:off + take]
            self.pos += take
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def open_remote_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 16))


if __name__ == '__main__':
    url = sys.argv[1]
    zf = open_remote_zip(url)
    for i in zf.infolist():
        print(f"{i.file_size:12d}  {i.filename}")
