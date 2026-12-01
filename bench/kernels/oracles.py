"""Independent host models for checked-in workload vectors (not timed)."""
import re

SEEDS = (0, 1, 7)

def hash16(values):
    h = 0
    for v in values:
        h = (h * 31 + v) & 65535
    return h

def expected(name, seed):
    if name == 'crc16':
        crc = seed
        for i in range(256):
            crc ^= (i ^ seed) << 8
            for _ in range(8):
                crc = ((crc << 1) ^ (0x1021 if crc & 0x8000 else 0)) & 65535
        return crc
    if name == 'sort':
        a = [i if seed == 0 else 63-i if seed == 1 else ((i*109+seed)&65535)^((i*17<<3)&65535) for i in range(64)]
        return hash16(sorted(a))
    if name == 'matrix':
        a = [(i+seed)&15 for i in range(64)]
        b = [(i*3+seed)&15 for i in range(64)]
        return hash16(sum(a[y*8+k]*b[k*8+x] for k in range(8)) for y in range(8) for x in range(8))
    if name == 'huffman':
        node = 0
        symbols = []
        for i in range(128):
            byte = (i*73+seed)&255
            for b in range(7,-1,-1):
                bit = (byte>>b)&1
                if node == 0 and bit == 1:
                    node = 1
                elif node == 1 and bit == 1:
                    node = 2
                else:
                    symbols.append(65+node+(bit if node == 2 else 0))
                    node = 0
        return hash16(symbols)^node
    if name == 'parse':
        s = str(seed%10)+'2,345;0 78x9012/34 56:789;10 2345,67 890!12 34 56'
        return sum(map(int,re.findall(r'\d+',s)))&65535
    if name == 'physics':
        # Two substeps with right-wall reflection; px/py sampled before hull clamp.
        total = 0
        for i in range(4):
            x,y,vx=1580+i*16+(seed&15 if i==0 else 0),1180+i*16,32
            for _ in range(2):
                x,y=x+vx,y+32
                if x>1600 and vx>0:
                    x,vx=1600,-vx
                    total+=1
            total+=(x>>4)+(y>>4)
        return total
    if name == 'score':
        pts=(1200*25+5)//10
        pts=(pts*35+5)//10
        pts=pts*7//10
        return hash16(f'{123456+seed+pts:>9}'.encode())
    if name == 'entity':
        ys=[(100+seed)*64]*8
        vys=[-512]*8
        sums=[8*(100+seed)]
        for _ in range(4):
            for i in range(8):
                vys[i]+=(i%4+1)*64
                ys[i]+=vys[i]>>2
            sums.append(sum(y>>6 for y in ys))
        return hash16(sums+[0,0,0])
    if name == 'lifecycle':
        s=(seed+1)&255
        acc=0
        def rec(v):
            nonlocal acc
            acc=(acc*31+v)&65535
        active=[True]*4
        ttl=[(i&1)+1 for i in range(4)]
        tag=[(i+s)&255 for i in range(4)]
        audit=[(i+s)&255 for i in range(4)]
        for _ in range(2):
            for i in range(4):
                if active[i]:
                    if ttl[i]==0:
                        rec(10+i+tag[i])
                        rec(90+ttl[i])
                        active[i]=False
                    else:
                        ttl[i]-=1
        for i in range(4):
            if active[i]:
                rec(10+i+tag[i])
                rec(90+ttl[i])
                active[i]=False
            rec(50+audit[i])
        return acc
    if name == 'scan':
        s = seed & 255
        streaks = [
            (1 if ((i + s) & 1) else 0, (i * 7 + s) & 255, (i * 11 + 4) & 255, 8, 0x18 ^ i)
            for i in range(4)
        ]
        act = [1 if i < (s & 3) else 0 for i in range(4)]
        sx = [i * 10 for i in range(4)]
        sy = [i * 20 for i in range(4)]
        checksum = seed & 65535
        for i in range(4):
            a, col, y, h, pat = streaks[i]
            if a != 0:
                checksum = (checksum + (col ^ (y << 1)) + pat) & 65535
                streaks[i] = (0, col, y, h, pat)
        for x, y, boosted, clr in ((120, -40 & 65535, True, 5), (240, 60, False, 3)):
            for i in range(4):
                if act[i] == 0:
                    flags = 0x01 | ((clr & 0x07) << 4) | (0x02 if boosted else 0)
                    act[i] = flags
                    sx[i] = x
                    sy[i] = y
                    break
        h = checksum
        for i in range(4):
            h = (h * 31 + streaks[i][0] + act[i]) & 65535
            h = (h * 31 + sx[i] + sy[i]) & 65535
        return h
    if name == 'cooldown':
        s = seed & 255
        beam = [(i + s) & 3 for i in range(4)]
        tri = [(i * 2 + s) & 3 for i in range(4)]
        charge = [(252 + ((i + s) & 3)) & 255 for i in range(4)]
        for _ in range(4):
            for i in range(4):
                beam[i] = max(0, beam[i] - 1)
                tri[i] = max(0, tri[i] - 1)
                charge[i] = min(255, charge[i] + 1)
        h = 0
        for i in range(4):
            h = (h * 31 + beam[i]) & 65535
            h = (h * 31 + tri[i]) & 65535
            h = (h * 31 + charge[i]) & 65535
        return h
    raise ValueError(name)

if __name__ == '__main__':
    from pathlib import Path
    path=Path(__file__).with_name('vectors.tsv')
    path.write_text(''.join(f'{name}\t{seed}\t{expected(name,seed)}\n' for name in ('crc16','sort','matrix','huffman','parse','physics','score','entity','lifecycle','scan','cooldown') for seed in SEEDS))
