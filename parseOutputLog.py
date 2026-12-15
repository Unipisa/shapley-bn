#!/usr/bin/env python3
"""Common input states behind each non-zero KO/KI. Usage: python trace_ko_ki.py run.log > summary.tsv"""
import re
import sys
import numpy as np

MAP = re.compile(r"(\d+): \[(.*)\]\s*$")
NODE = re.compile(r"-{2,}([^\s-]+)-{2,}\s*$")
VAL = re.compile(r"(\S+)\s+KO:\s*(\S+)\s*\|\s*KI:\s*(\S+)")

bit, mapping, stats = {}, {}, {}   # input->bit, rowid->bitmask, (node,kind)->(n,AND,OR)
masks = output = node = None
print("output\tnode\ttype\tvalue\tn_rows\talways_ON\talways_OFF")

with open(sys.argv[1], errors="replace") as fh:
    for line in fh:                                   # one line at a time
        if line[0].isdigit() and (m := MAP.match(line)):
            mask = 0
            for name in re.findall(r"'([^']+)'", m[2]):
                mask |= 1 << bit.setdefault(name, len(bit))   # max 64 inputs
            mapping[int(m[1])] = mask
        elif "RESULT for output" in line:
            output = line.split("RESULT for output")[1].strip(" -\n")
            stats = {}
            if masks is None:
                masks = np.zeros(max(mapping) + 1, dtype=np.uint64)
                masks[list(mapping)] = list(mapping.values())
        elif output is None:
            continue
        elif m := NODE.match(line):
            node = m[1]
        elif line.startswith(("KO\t", "KI\t", "KO ", "KI ")) and "[" in line:
            body = line[line.index("[") + 1 : line.rindex("]")]
            if body:
                sel = masks[np.fromstring(body, dtype=np.int64, sep=",")]
                stats[node, line[:2]] = (sel.size, int(np.bitwise_and.reduce(sel)),
                                         int(np.bitwise_or.reduce(sel)))
        elif m := VAL.match(line):
            for kind, value in (("KO", m[2]), ("KI", m[3])):
                if float(value) == 0:
                    continue
                n, all_on, any_on = stats.get((m[1], kind), (0, 0, 0))
                on = [k for k, b in bit.items() if n and all_on >> b & 1]
                off = [k for k, b in bit.items() if n and not any_on >> b & 1]
                print(output, m[1], kind, value, n, ",".join(sorted(on)) or "-",
                      ",".join(sorted(off)) or "-", sep="\t")