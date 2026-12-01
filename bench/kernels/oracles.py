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
    if name == 'walls':
        def s16(v):
            v &= 0xFFFF
            return v - 0x10000 if v >= 0x8000 else v
        segs = [
            (100, 100, 200, 180, 100, 80, 12, -8, 10, 90, 80, 220, 1),
            (120, 140, 220, 240, 100, 100, -10, 6, 20, 110, 90, 260, 2),
            (160, 180, 260, 260, 100, 80, 8, 10, 30, 140, 120, 300, 1),
            (200, 200, 300, 320, 100, 120, -6, -12, 40, 160, 150, 340, 3),
            (40, 250, 120, 350, 80, 100, 14, -4, 10, 80, 200, 360, 2),
            (150, 250, 230, 350, 80, 100, -14, -4, 60, 200, 200, 360, 2),
            (80, 280, 180, 360, 100, 80, 4, 14, 20, 180, 240, 380, 1),
            (10, 300, 240, 380, 230, 80, -4, 12, 5, 220, 250, 400, 3),
        ]
        s = s16(seed)
        orbs = [
            [s16(110 + s), s16(120 + s), 4, 8, (45 + (seed & 255)) & 255, 150, 1],
            [s16(180 + s), 210, -6, 10, 60, 230, 1],
            [100, s16(290 + s), 8, -4, 55, 290, 1],
        ]
        hits = 0
        def nudge(o, wi):
            nonlocal hits
            o[2] = s16(o[2] + segs[wi][6])
            o[3] = s16(o[3] + segs[wi][7])
            hits = (hits + segs[wi][12]) & 0xFFFF
        for _ in range(4):
            for o in orbs:
                if o[6] == 0:
                    continue
                bx, by = o[4], o[5]
                if 260 <= by <= 350 and 40 <= bx <= 75:
                    nudge(o, 4)
                    bx, by = o[4], o[5]
                if by < 161:
                    ws, we = 0, 2
                elif by < 246:
                    ws, we = (2 if bx < 20 else 0), 4
                else:
                    ws, we = (4 if bx < 120 else 0), 8
                for wi in range(ws, we):
                    sg = segs[wi]
                    if bx < sg[8] or bx > sg[9] or by < sg[10] or by > sg[11]:
                        continue
                    d = s16(s16(o[0] - sg[0]) + s16(o[1] - sg[1]))
                    if d > 512 or d < -512:
                        continue
                    o[0] = s16(o[0] + sg[6])
                    o[1] = s16(o[1] + sg[7])
                    o[2] = s16(o[2] + (sg[4] >> 4))
                    o[3] = s16(o[3] + (sg[5] >> 4))
                    if sg[12] == 2:
                        nudge(o, wi)
                    hits = (hits + sg[12]) & 0xFFFF
        h = hits
        for o in orbs:
            h = (h * 31 + (o[0] & 0xFFFF) + (o[1] & 0xFFFF)) & 0xFFFF
            h = (h * 31 + (o[2] & 0xFFFF) + (o[3] & 0xFFFF)) & 0xFFFF
        return h
    if name == 'range':
        s = seed & 255
        segs = [
            (1, 200, 3, 1), (5, 180, 7, 2), (10, 160, 11, 3), (20, 140, 13, 4),
            (0, 255, 17, 5), (4, 220, 19, 6), (8, 190, 23, 7), (12, 170, 29, 8),
        ]
        buf = [((i * 3) & 255) ^ s for i in range(256)]
        start = ((s & 7) + 2) & 255
        end = (40 + ((s & 7) * 4)) & 255
        bx = (8 + s * 5) & 255
        ws = 2 if bx < 10 else 0
        a = sum((nx + ny) for mn, mx, nx, ny in segs[ws:] if mn <= bx <= mx) & 0xFFFF
        b = sum(buf[i] for i in range(start, end)) & 0xFFFF
        c = sum(buf[i] + i for i in range(start, end)) & 0xFFFF
        return (a * 31 + b * 7 + c) & 0xFFFF
    if name == 'palette':
        pals = [
            ([0x00, 0x09, 0x12, 0x1B, 0x24, 0x2D, 0x36, 0x3F], [0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47]),
            ([0x38, 0x31, 0x2A, 0x23, 0x1C, 0x15, 0x0E, 0x07], [0x47, 0x46, 0x45, 0x44, 0x43, 0x42, 0x41, 0x40]),
            ([0x04, 0x15, 0x26, 0x37, 0x0B, 0x1C, 0x2D, 0x3E], [0x42, 0x45, 0x41, 0x46, 0x43, 0x47, 0x40, 0x44]),
            ([0x3F, 0x2E, 0x1D, 0x0C, 0x3B, 0x2A, 0x19, 0x08], [0x46, 0x43, 0x47, 0x42, 0x45, 0x40, 0x44, 0x41]),
        ]
        pal_idx = seed & 3
        fade_dir = (seed >> 2) & 1
        acc = seed & 0xFFFF
        def commit(rb, g):
            nonlocal acc
            h = acc
            for i in range(8):
                h = (h * 31 + rb[i] + (g[i] << 1)) & 0xFFFF
            acc = h
        prbs, pgs = pals[pal_idx]
        for step in range(8):
            lv = step if fade_dir else (7 - step)
            rb = [((((prbs[i] >> 3) & 7) * lv // 7) << 3) | (((prbs[i] & 7) * lv) // 7) for i in range(8)]
            g = [0x40 | (((pgs[i] & 7) * lv) // 7) for i in range(8)]
            commit(rb, g)
        prbs, pgs = pals[(pal_idx + 1) & 3]
        for step in range(8):
            rb, g = [], []
            for i in range(8):
                r0, b0, g0 = (prbs[i] >> 3) & 7, prbs[i] & 7, pgs[i] & 7
                r = 7 - (((7 - r0) * step) // 7)
                b = 7 - (((7 - b0) * step) // 7)
                gv = 7 - (((7 - g0) * step) // 7)
                rb.append((r << 3) | b)
                g.append(0x40 | gv)
            commit(rb, g)
        return acc
    raise ValueError(name)

if __name__ == '__main__':
    from pathlib import Path
    path=Path(__file__).with_name('vectors.tsv')
    path.write_text(''.join(f'{name}\t{seed}\t{expected(name,seed)}\n' for name in ('crc16','sort','matrix','huffman','parse','physics','score','entity','lifecycle','scan','cooldown','walls','range','palette') for seed in SEEDS))
