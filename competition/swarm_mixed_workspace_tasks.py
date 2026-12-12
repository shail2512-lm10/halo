"""Original fixture workspaces and private references for the swarm mixture."""

import json
from collections.abc import Iterator

from competition.swarm_synthetic_workspace_tasks import SYNTHETIC_WORKSPACES

_FILE_TOOLS = ("list_files", "read_file", "write_file")


def _record(split, family, slug, statement, files, reference, *, commands=(), rubric=None):
    problem_id = f"authored:{slug}"
    tools = list(_FILE_TOOLS)
    fixture = {"files": files, "tools": tools, "writable": list(reference)}
    if commands:
        tools.append("run_bash_command")
        fixture["commands"] = list(commands)
    return {
        "split": split,
        "public": {"problem_id": problem_id, "family": family, "statement": statement, "workspace": fixture},
        "private": {
            "problem_id": problem_id,
            "reference_files": reference,
            "workspace": {"files": reference} if rubric is None else rubric,
        },
    }


# An optional final field holds the original and corrected policy module.
_REPAIRS = (
    ("kiln-alarm", "Print the first one-based position of a reading at or above 870, or 0 if none qualifies.",
     "temps = list(map(int, input().split()))",
     "print(next((i for i,n in enumerate(temps) if n > 870), 0))",
     "print(next((i for i,n in enumerate(temps, 1) if n >= 870), 0))",
     (("870 910", "1"), ("860 869 870", "3"), ("872", "1"), ("820", "0"))),
    ("berth-order", "Sort comma-separated berth codes in ascending numeric order by the suffix after B.",
     "codes = input().split(',')", "print(','.join(sorted(codes)))",
     "print(','.join(sorted(codes, key=lambda code: int(code[1:]))))",
     (("B3,B11,B1", "B1,B3,B11"), ("B40,B4", "B4,B40"), ("B6", "B6"))),
    ("studio-clock", "Convert total minutes to a 24-hour clock. Zero-pad HH:MM and wrap after midnight.",
     "total = int(input())", "print(f'{total // 60}:{total % 60}')",
     "print(f'{total // 60 % 24:02}:{total % 60:02}')", (("1445", "00:05"), ("7", "00:07"), ("1439", "23:59"))),
    ("parcel-free-space", "Read a capacity followed by a line of weights. Print spare capacity and overload "
     "in that order, both nonnegative and separated by a space.",
     "capacity = int(input())\nloads = list(map(int, input().split()))",
     "print(capacity - sum(loads), 0)",
     "used = sum(loads)\nprint(max(0, capacity - used), max(0, used - capacity))",
     (("12\n7 8", "0 3"), ("20\n4 5", "11 0"), ("2\n2", "0 0"))),
    ("station-label", "Lowercase a station label, trim outer underscores, and replace each interior run "
     "of underscores with a single hyphen.",
     "label = input()", "print(label.replace('_', '-'))",
     "print('-'.join(fragment for fragment in label.lower().split('_') if fragment))",
     (("__East__RIDGE_", "east-ridge"), ("UP", "up"), ("a___b_c_", "a-b-c"))),
    ("rental-coupons", "Print the repeated coupon codes separated by spaces, once each, in the order "
     "their second occurrences appear. Print an empty line when all codes are distinct.",
     "codes = input().split()", "print(' '.join(sorted(set(codes))))",
     "seen = set()\nrepeats = {}\nfor code in codes:\n    if code in seen:\n"
     "        repeats.setdefault(code, None)\n    seen.add(code)\nprint(' '.join(repeats))",
     (("A B C C A B A", "C A B"), ("F G H", ""), ("k k k", "k"))),
    ("tram-stops", "Read hyphen-separated stops and then a chosen stop on its own line. Print the preceding "
     "and following stops with a space between them. Use NONE for a missing neighbor.",
     "route = input().split('-')\ntarget = input()", "i = route.index(target)\nprint(route[i-1], route[(i+1) % len(route)])",
     "i = route.index(target)\nprint(route[i - 1] if i else 'NONE', "
     "route[i + 1] if i + 1 < len(route) else 'NONE')",
     (("B-M-D\nB", "NONE M"), ("B-M-D\nM", "B D"), ("B-M-D\nD", "M NONE"), ("W\nW", "NONE NONE"))),
    ("poster-ink", "Read cyan, magenta, and yellow stock counts. Each poster takes 2 cyan, 1 magenta, and "
     "3 yellow. Print the maximum number of complete posters.",
     "cyan, magenta, yellow = map(int, input().split())", "print(min(cyan, magenta, yellow))",
     "print(min(cyan // 2, magenta, yellow // 3))", (("10 4 11", "3"), ("5 9 80", "2"), ("50 0 50", "0"))),
    ("trail-altitude", "Print total climbed meters and total descended meters, both nonnegative, "
     "using transitions between consecutive altitude readings only.",
     "levels = list(map(int, input().split()))", "print(max(levels) - min(levels), 0)",
     "changes = [b-a for a,b in zip(levels, levels[1:])]\n"
     "print(sum(n for n in changes if n > 0), -sum(n for n in changes if n < 0))",
     (("100 120 105 130", "45 15"), ("210 200 200", "0 10"), ("10", "0 0"), ("-2 1 -3", "3 4"))),
    ("meter-baseline", "Print the lower median of integer samples after discarding the -1 missing-data "
     "marker. If all readings are missing, print NA.",
     "samples = list(map(int, input().split()))", "print(sorted(samples)[len(samples) // 2])",
     "present = sorted(n for n in samples if n != -1)\n"
     "print(present[(len(present) - 1) // 2] if present else 'NA')",
     (("-1 7 10 -1 5 8", "7"), ("12 3 7", "7"), ("-1 -1", "NA"), ("0", "0"))),
    ("voucher-deduction", "Two lines contain customer balances and deductions in matching order. "
     "Output each remaining balance capped at zero. Keep customer order and separate balances by spaces.",
     "balances = list(map(int, input().split()))\ndeductions = list(map(int, input().split()))",
     "print(sum(balances) - sum(deductions))",
     "print(*(max(0, balance - deduction) for balance, deduction in zip(balances, deductions)))",
     (("8 3 10\n2 9 0", "6 0 10"), ("7\n9", "0"), ("5 6\n5 5", "0 1"))),
    ("shelf-letter-range", "Read two uppercase shelf letters. Print all the letters between them, including "
     "both endpoints, in the direction of the request, separated by commas.",
     "first, last = input().split()", "print(','.join(chr(n) for n in range(ord(first), ord(last))))",
     "start, end = ord(first), ord(last)\nstep = 1 if end >= start else -1\n"
     "print(','.join(chr(n) for n in range(start, end + step, step)))",
     (("K F", "K,J,I,H,G,F"), ("A C", "A,B,C"), ("Q Q", "Q"))),
    ("survey-score-label", "Update bands.py for survey policy low on 0 through 3, medium on 4 through 7, "
     "and high on 8 through 10. Have main.py display the lowercase policy label.",
     "from bands import label\nscore = int(input())", "print(label(score).upper())", "print(label(score))",
     (("3", "low"), ("4", "medium"), ("7", "medium"), ("8", "high")),
     ("bands.py", "def label(score):\n    return 'low' if score < 5 else 'high'\n",
      "def label(score):\n    return 'low' if score < 4 else 'medium' if score < 8 else 'high'\n")),
    ("crate-translation", "Map W, B, and G to wood, brass, and glass in materials.py. The CLI reads code "
     "then count on one line, and outputs count then material with a single separating space.",
     "from materials import material\ncode, count = input().split()", "print(material(code), count)",
     "print(count, material(code))", (("B 3", "3 brass"), ("G 0", "0 glass"), ("W 16", "16 wood")),
     ("materials.py", "def material(code):\n    return {'W':'wood','B':'bronze','G':'glue'}[code]\n",
      "def material(code):\n    return {'W':'wood','B':'brass','G':'glass'}[code]\n")),
    ("delivery-cents", "Use rates.py for a base of 215 cents and 19 cents per mile. The delivery client "
     "reads whole miles and shows the price in dollars with two decimal digits and no currency symbol.",
     "from rates import cost\ndistance = int(input())", "print(cost(distance))",
     "cents = cost(distance)\nprint(f'{cents // 100}.{cents % 100:02}')",
     (("0", "2.15"), ("10", "4.05"), ("4", "2.91")),
     ("rates.py", "def cost(distance):\n    return 200 + 15 * distance\n",
      "def cost(distance):\n    return 215 + 19 * distance\n")),
    ("library-affixes", "The book return client reads a shelf code. In shelves.py map J to junior, A to adult, "
     "and any other code to unknown. Enclose the printed label in square brackets.",
     "from shelves import name\ncode = input()", "print(f'({name(code)})')", "print(f'[{name(code)}]')",
     (("A", "[adult]"), ("J", "[junior]"), ("R", "[unknown]")),
     ("shelves.py", "def name(code):\n    return {'J':'juvenile','A':'adult'}[code]\n",
      "def name(code):\n    return {'J':'junior','A':'adult'}.get(code,'unknown')\n")),
    ("garden-zone", "An irrigation client reads a row and column. In rules.py assign rows below 3 to "
     "north and higher rows including 3 to south. Display zone then column with a slash between them.",
     "from rules import zone\nrow, column = map(int, input().split())", "print(column, zone(row), sep='/')",
     "print(zone(row), column, sep='/')", (("3 4", "south/4"), ("2 5", "north/5"), ("0 8", "north/8")),
     ("rules.py", "def zone(row):\n    return 'north' if row <= 3 else 'south'\n",
      "def zone(row):\n    return 'north' if row < 3 else 'south'\n")),
    ("coffee-bags", "A roaster reads the available grams. Set the capacity in stock.py to 340 grams. "
     "Print the number of complete bags and the remaining grams, separated by a space.",
     "from stock import CAPACITY\nweight = int(input())", "print(weight % CAPACITY, weight // CAPACITY)",
     "print(*divmod(weight, CAPACITY))", (("705", "2 25"), ("340", "1 0"), ("339", "0 339"), ("0", "0 0")),
     ("stock.py", "CAPACITY = 320\n", "CAPACITY = 340\n")),
    ("buoy-direction", "A buoy reads degrees clockwise from north. The compass module should classify 315–359 "
     "and 0–44 as N, 45–134 as E, 135–224 as S, and 225–314 as W. Print direction and the code with a space.",
     "from compass import classify\ndegrees = int(input())", "print(classify(degrees))",
     "print('direction', classify(degrees))",
     (("330", "direction N"), ("45", "direction E"), ("134", "direction E"), ("225", "direction W")),
     ("compass.py", "def classify(degrees):\n    return 'NESW'[degrees // 90]\n",
      "def classify(degrees):\n    return 'NESW'[((degrees + 45) // 90) % 4]\n")),
    ("pottery-firing", "Read F or S followed by a piece count. Set heat.py to 18 minutes for each F piece "
     "and 23 for each S piece. Display the count followed by total minutes with a comma between them.",
     "from heat import minutes\nclay, count = input().split()\ncount = int(count)",
     "print(minutes(clay), count, sep=',')", "print(count, minutes(clay) * count, sep=',')",
     (("F 2", "2,36"), ("S 1", "1,23"), ("S 4", "4,92")),
     ("heat.py", "def minutes(clay):\n    return {'F':16,'S':17}[clay]\n",
      "def minutes(clay):\n    return {'F':18,'S':23}[clay]\n")),
    ("workshop-defects", "Read alternating product and count tokens. Sum counts per product and print "
     "each product=count on its own line in alphabetical product order.",
     "items = input().split()", "print(' '.join(f'{part}={count}' for part,count in zip(items[::2],items[1::2])))",
     "totals = {}\nfor part,count in zip(items[::2],items[1::2]):\n"
     "    totals[part] = totals.get(part, 0) + int(count)\nfor part in sorted(totals):\n    print(f'{part}={totals[part]}')",
     (("nut 2 pin 1 nut 1", "nut=3\npin=1"), ("rim 9 axle 3", "axle=3\nrim=9"), ("rim 0", "rim=0"))),
    ("choir-overlap", "Two choirs submit separate lines of singer IDs. Print the count of common distinct "
     "IDs followed by those IDs in ascending numeric order, all separated by spaces.",
     "first = set(map(int,input().split()))\nsecond = set(map(int,input().split()))",
     "print(len(first) + len(second), *sorted(first | second))",
     "common = first & second\nprint(len(common), *sorted(common))",
     (("3 1 3 2\n2 3 8", "2 2 3"), ("4 1\n2 8", "0"), ("12 8\n8 12", "2 8 12"))),
    ("textile-measure", "A loom reads millimeters and prints meters with three decimal digits followed by m. "
     "Set the correct conversion constant in measures.py and zero-pad the fractional part in main.py.",
     "from measures import PER_METER\nvalue = int(input())", "print(f'{value // PER_METER}:{value % PER_METER}m')",
     "print(f'{value // PER_METER}.{value % PER_METER:03}m')",
     (("2007", "2.007m"), ("29", "0.029m"), ("1000", "1.000m"), ("12345", "12.345m")),
     ("measures.py", "PER_METER = 100\n", "PER_METER = 1000\n")),
    ("fountain-valves", "Read a line of valve commands. A plus opens the named valve and a minus closes it. "
     "Repeated changes are allowed. Print the names still open, alphabetically with spaces.",
     "commands = input().split()", "print(*sorted(c[1:] for c in commands if c.startswith('+')))",
     "active = set()\nfor command in commands:\n    valve = command[1:]\n    if command[0] == '+':\n"
     "        active.add(valve)\n    else:\n        active.discard(valve)\nprint(*sorted(active))",
     (("+w +e -w +w +e", "e w"), ("-a +b -b", ""), ("+g -g +z", "z"))),
    ("rehearsal-gaps", "Read an ordered list of rehearsal times as minute offsets. Print the smallest "
     "strictly positive gap between adjacent events, or NONE when no positive gap exists.",
     "times = list(map(int,input().split()))", "print(min(b-a for a,b in zip(times,times[1:])))",
     "print(min((b-a for a,b in zip(times,times[1:]) if b>a), default='NONE'))",
     (("4 4 9 13", "4"), ("2", "NONE"), ("5 5 5", "NONE"), ("3 8 19", "5"))),
    ("staff-cohort", "Read colon-separated staff names. Pair adjacent names and print one pair on each "
     "line joined by +. Pair an unpaired final name with open.",
     "names = input().split(':')", "print('\\n'.join(a+'+'+b for a,b in zip(names[::2],names[1::2])))",
     "for i in range(0, len(names), 2):\n    partner = names[i+1] if i+1 < len(names) else 'open'\n"
     "    print(names[i] + '+' + partner)",
     (("Lian:Miro:Pax", "Lian+Miro\nPax+open"), ("Ana", "Ana+open"), ("Ivo:Keri", "Ivo+Keri"))),
    ("toll-rounding", "Read the mass in kilograms. Implement 40 cents per started 250 kg up to 2500 kg "
     "and 55 cents per started 250 kg above that in tolls.py. Print the total cents followed immediately by c.",
     "from tolls import price\nmass = int(input())", "print(price(mass))", "print(f'{price(mass)}c')",
     (("251", "80c"), ("2500", "400c"), ("2501", "455c"), ("3000", "510c"), ("0", "0c")),
     ("tolls.py", "def price(mass):\n    return mass // 250 * 40\n",
      "def price(mass):\n    blocks = (mass + 249) // 250\n    return min(blocks,10)*40 + max(0,blocks-10)*55\n")),
    ("proofing-window", "Read open, close, and current minute offsets from midnight. Output OPEN if the "
     "current time is in the interval including open and excluding close. Support midnight wrap. "
     "Equal endpoints are always CLOSED.",
     "opens, closes, now = map(int,input().split())", "print('OPEN' if opens <= now <= closes else 'CLOSED')",
     "active = opens <= now < closes if opens <= closes else now >= opens or now < closes\n"
     "print('OPEN' if active else 'CLOSED')",
     (("1380 60 40", "OPEN"), ("1380 60 60", "CLOSED"), ("480 540 480", "OPEN"), ("60 60 60", "CLOSED"))),
    ("woodcut-rotation", "Read a printable ASCII line then a signed integer. Rotate the line to the right "
     "by that count, interpreting negative counts as left rotations. An empty line stays empty.",
     "label = input()\noffset = int(input())", "print(label[offset:] + label[:offset])",
     "if label:\n    offset %= len(label)\n    label = label[-offset:] + label[:-offset]\nprint(label)",
     (("abcde\n2", "deabc"), ("ABC\n-1", "BCA"), ("abcd\n6", "cdab"), ("\n9", ""))),
    ("estimate-buckets", "Read a line of task durations. In bucket.py classify less than 15 minutes as fast, "
     "15 through 45 as standard, and over 45 as long. Print the three category counts in that order.",
     "from bucket import bucket\ndurations = list(map(int,input().split()))",
     "print(*(bucket(minutes) for minutes in durations))",
     "counts = [0,0,0]\nfor minutes in durations:\n    counts[bucket(minutes)] += 1\nprint(*counts)",
     (("14 15 45 46 1", "2 2 1"), ("45 45 15", "0 3 0"), ("61", "0 0 1"), ("", "0 0 0")),
     ("bucket.py", "def bucket(minutes):\n    return minutes // 15\n",
      "def bucket(minutes):\n    return 0 if minutes < 15 else 1 if minutes <= 45 else 2\n")),
)


def _repository_records():
    for index, (slug, statement, setup, broken, fixed, cases, *module) in enumerate(_REPAIRS):
        files = {"main.py": f"{setup}\n{broken}\n"}
        reference = {"main.py": f"{setup}\n{fixed}\n"}
        dependencies = []
        if module:
            path, original, replacement = module[0]
            files[path] = original
            reference[path] = replacement
            dependencies.append(path)
        rubric = {
            "entrypoint": "main.py",
            "dependencies": dependencies,
            "stdin_tests": [{"input": f"{line}\n", "output": f"{answer}\n"} for line, answer in cases],
        }
        yield _record(
            "train" if index < 24 else "valid",
            "repository", slug, f"{statement}\n\nRepair the workspace entrypoint main.py.", files, reference, rubric=rubric,
        )


_TERMINAL_RUNBOOKS = (
    ("packing-regions", "extract the region in column two from each pipe-delimited packing record",
     "p10|NW|12\np11|SE|3\np12|NE|5\n", "cut -d '|' -f 2", "cut -d '|' -f 1", "NW\nSE\nNE\n"),
    ("inspection-faults", "keep lines containing the whole case-sensitive word FAIL",
     "floor PASS\nframe FAIL\nFAILOVER ready\npanel fail\nseal FAIL\n", "grep -w FAIL", "grep -i fail",
     "frame FAIL\nseal FAIL\n"),
    ("nightly-last-events", "retain the latest two events, keeping their recorded order",
     "preflight\nready\nbegin\npack\nfinish\n", "tail -n 2", "head -n 2", "pack\nfinish\n"),
    ("batch-component-numbers", "sort the identifier rows by their numeric suffix after the colon",
     "tube:11\nclip:2\nmask:8\npin:3\n", "sort -t : -k 2,2n", "sort -t : -k 2,2",
     "clip:2\npin:3\nmask:8\ntube:11\n"),
    ("packaging-adjacent-runs", "count each adjacent run of matching box names independently",
     "round\nround\nsquare\nround\nhex\nhex\n", "uniq -c | sed 's/^ *//'", "sort | uniq -c | sed 's/^ *//'",
     "2 round\n1 square\n1 round\n2 hex\n"),
    ("bench-pair-labels", "pair sequential test labels into two columns separated by a literal colon",
     "T31\nT20\nT11\nT07\n", "paste -s -d ':\\n' -", "paste -s -d '-\\n' -", "T31:T20\nT11:T07\n"),
    ("translation-shell-labels", "raise ASCII letters to uppercase and preserve digits and punctuation",
     "bay-q7\nHinge_2\nfold.C4\n", "tr '[:lower:]' '[:upper:]'", "tr -d '[:digit:]'",
     "BAY-Q7\nHINGE_2\nFOLD.C4\n"),
    ("film-freeze-notes", "discard comment records whose very first character is #",
     "# notes\nscene-1\nscene#2\n# obsolete\nscene-3\n", "grep -v '^#'", "grep -v '#'",
     "scene-1\nscene#2\nscene-3\n"),
    ("sampling-even-lines", "keep every second sampling row beginning with line two",
     "sample-x\nsample-v\nsample-y\nsample-s\nsample-p\n", "awk 'NR % 2 == 0'", "awk 'NR % 2 == 1'",
     "sample-v\nsample-s\n"),
    ("serial-catalog", "remove only leading zeroes from serials, leaving exactly one zero for an all-zero serial",
     "00041\n0020\n000\n600\n", "sed -e 's/^0*//' -e 's/^$/0/'", "sed 's/0//g'", "41\n20\n0\n600\n"),
    ("launch-blank-rows", "strip blank rows and whitespace-only rows while preserving other rows byte for byte",
     "calibrate\n  \nscan right\n\n  keep this indent\n", "grep -v '^[[:space:]]*$'", "grep -v '^$'",
     "calibrate\nscan right\n  keep this indent\n"),
    ("grocer-expensive-items", "keep labels whose second, space-separated field is at least 10",
     "leeks 12\nplums 8\nrice 10\npasta 4\n", "awk '$2 >= 10 { print $1 }'", "awk '$2 > 10 { print $1 }'",
     "leeks\nrice\n"),
    ("checkout-word-span", "count total space-delimited words across the entire note",
     "sort labels\nbox stamp receipt\npack\n", "awk '{sum += NF} END {print sum}'", "awk 'END {print NR}'", "6\n"),
    ("leaf-size-highwater", "emit the highest leaf-size reading, even when input is out of order",
     "18\n7\n19\n3\n9\n", "sort -n | tail -n 1", "sort | tail -n 1", "19\n"),
    ("door-pin-digits", "keep digits and line breaks only, with all other characters removed",
     "slot-972\npairA61B\nleft#5\n", "tr -cd '0-9\\n'", "tr -cd '0-9'", "972\n61\n5\n"),
    ("manual-page-window", "retain only lines two through four of the setup checklist",
     "footer\ncheck lens\nwipe stand\ntest switch\nfile report\n", "sed -n '2,4p'", "sed -n '2,5p'",
     "check lens\nwipe stand\ntest switch\n"),
    ("shipping-code-map", "replace each semicolon field delimiter with a comma without sorting any records",
     "crate;orange;34\nbox;blue;15\n", "tr ';' ','", "tr ';' ':'", "crate,orange,34\nbox,blue,15\n"),
    ("fuel-calibration-total", "sum the signed inventory readings and print only one integer",
     "40\n-17\n12\n-3\n", "awk '{sum += $1} END {print sum}'", "awk 'END {print $1}'", "32\n"),
    ("ledger-pair-swap", "swap the two comma-delimited columns, preserving line order and the comma delimiter",
     "lilac,C7\nhazel,A1\ncedar,B2\n", "awk -F , '{print $2 \",\" $1}'", "awk -F , '{print $1 \",\" $2}'",
     "C7,lilac\nA1,hazel\nB2,cedar\n"),
    ("archive-prefix-batch", "return filenames ending exactly in .raw, in the order listed",
     "lot1.raw\nlot2.raw.old\nlot3raw\nnew04.raw\n", "grep '\\.raw$'", "grep 'raw'", "lot1.raw\nnew04.raw\n"),
    ("ticket-unique-count", "count distinct receipt IDs regardless of how far apart repeats occur",
     "r7\nr3\nr7\nr6\nr3\nr2\n", "sort -u | awk 'END {print NR}'", "uniq | awk 'END {print NR}'", "4\n"),
    ("cart-order-backwards", "show cart routing lines in reverse input order without sorting by their values",
     "west 6\nannex 5\nlobby 2\n", "awk '{a[NR]=$0} END {for(i=NR;i>0;i--) print a[i]}'",
     "sort -r", "lobby 2\nannex 5\nwest 6\n"),
    ("tag-trailing-strip", "trim trailing horizontal blanks only, retaining leading indentation",
     "   lamp-3 \nwire-2  \n  bolt-9\n", "sed 's/[[:blank:]]*$//'", "sed 's/^[[:blank:]]*//'",
     "   lamp-3\nwire-2\n  bolt-9\n"),
    ("print-queue-demote", "discard the header and sort the remaining ticket names alphabetically",
     "QUEUE\nalbum\nsoap\nboard\n", "tail -n +2 | sort", "sort -r | tail -n +2", "album\nboard\nsoap\n"),
    ("water-gauge-delta", "display the difference between each reading and its predecessor, omitting the first",
     "10\n16\n13\n13\n23\n", "awk 'NR>1 {print $1-prev} {prev=$1}'",
     "awk 'NR>1 {print prev-$1} {prev=$1}'", "6\n-3\n0\n10\n"),
    ("monthly-planner-columns", "select only columns one and three from the comma-separated planner, including its header",
     "day,worker,route\nTue,Mia,R9\nWed,Teo,R3\n", "cut -d , -f 1,3", "cut -d , -f 2,3",
     "day,route\nTue,R9\nWed,R3\n"),
    ("acoustic-threshold", "print the first row with a three-digit decibel value in column two",
     "A7 91\nA8 102\nA9 107\nA10 99\n", "awk '$2 >= 100 && $2 < 1000 {print; exit}'",
     "awk '$2 >= 100 {print}'", "A8 102\n"),
    ("frame-check-offset", "print each line after removing its first three characters",
     "OK|left\nOK|center\nNO|right\n", "cut -c 4-", "cut -c 3-", "left\ncenter\nright\n"),
    ("postcard-personalization", "emit all contact first names as a single comma-separated line in source order",
     "Lida Terry\nAri Cole\nBea Moen\n", "cut -d ' ' -f 1 | paste -sd , -", "cut -d ' ' -f 2 | paste -sd , -",
     "Lida,Ari,Bea\n"),
    ("harvest-stage", "preserve records containing ready in column one while keeping the entire original line",
     "ready plum 3\nhold pear 5\nunready fig 2\nready apple 4\n", "awk '$1 == \"ready\"'", "grep ready",
     "ready plum 3\nready apple 4\n"),
)




# Round-two replacements: verified harder designs for trained all-pass workspaces.

def _round_two_terminal(slug, statement, files, expected, commands):
    record = _record("train", "terminal", slug, statement, files, {"report.txt": expected}, commands=commands)
    record["public"]["workspace"]["tools"].remove("write_file")
    return record


_ROUND_TWO_SERVICE = {
    'cabinet-rotate-stock': _record("train", "service", 'warehouse-pick-queue',
        "Files stock.json and events.json describe bins and pick requests. First, collapse entries sharing an id, keeping only the one with the highest seq. Then process the remaining events sorted by seq ascending, breaking equal seq by id ascending. Ignore events with qty 0 (status ignored). Clamp each request to the bin's remaining capacity: status filled if fully met, partial if clamped above zero, rejected if nothing remains. Deduct applied quantities. The state lists bins in input order with their remaining capacity, and events in ascending id order with the applied quantity and status. Write the full state to state.json as one JSON line with recursively sorted keys, one space after commas and colons, and a trailing newline.",
        {'stock.json': '{"bins": [{"cap": 10, "id": "b1"}, {"cap": 5, "id": "b2"}, {"cap": 0, "id": "b3"}]}\n', 'events.json': '{"events": [{"bin": "b1", "id": "e1", "qty": 3, "seq": 3}, {"bin": "b1", "id": "e2", "qty": 8, "seq": 1}, {"bin": "b2", "id": "e3", "qty": 5, "seq": 2}, {"bin": "b3", "id": "e4", "qty": 2, "seq": 4}, {"bin": "b1", "id": "e5", "qty": 0, "seq": 5}, {"bin": "b1", "id": "e2", "qty": 6, "seq": 6}, {"bin": "b2", "id": "e6", "qty": 3, "seq": 7}, {"bin": "b1", "id": "e7", "qty": 4, "seq": 8}]}\n'},
        {'state.json': '{"bins": [{"id": "b1", "remaining": 0}, {"id": "b2", "remaining": 0}, {"id": "b3", "remaining": 0}], "events": [{"filled": 3, "id": "e1", "status": "filled"}, {"filled": 6, "id": "e2", "status": "filled"}, {"filled": 5, "id": "e3", "status": "filled"}, {"filled": 0, "id": "e4", "status": "rejected"}, {"filled": 0, "id": "e5", "status": "ignored"}, {"filled": 0, "id": "e6", "status": "rejected"}, {"filled": 1, "id": "e7", "status": "partial"}]}\n'}),
    'calendar-cutoff': _record("train", "service", 'helpdesk-assignment-revisions',
        'Files agents.json and tickets.json describe agents and ticket entries. Collapse entries sharing a ticket id, keeping the highest seq. Drop tickets whose final status is cancelled. Resolved tickets keep their agent but consume no capacity. Sort open tickets by priority ascending, then id ascending, and assign each to its agent while that agent has free capacity; otherwise status queued. Each output ticket holds only its agent, id, and final status, in ascending id order. Overwrite tickets.json with the full state as one JSON line with recursively sorted keys, one space after commas and colons, and a trailing newline.',
        {'agents.json': '{"agents": [{"cap": 2, "id": "a1"}, {"cap": 1, "id": "a2"}, {"cap": 0, "id": "a3"}]}\n', 'tickets.json': '{"tickets": [{"agent": "a1", "id": "t1", "pri": 2, "seq": 1, "status": "open"}, {"agent": "a1", "id": "t2", "pri": 1, "seq": 2, "status": "open"}, {"agent": "a1", "id": "t3", "pri": 1, "seq": 3, "status": "open"}, {"agent": "a2", "id": "t4", "pri": 1, "seq": 4, "status": "open"}, {"agent": "a2", "id": "t5", "pri": 1, "seq": 5, "status": "cancelled"}, {"agent": "a3", "id": "t6", "pri": 1, "seq": 6, "status": "open"}, {"agent": "a1", "id": "t7", "pri": 1, "seq": 7, "status": "open"}, {"agent": "a2", "id": "t8", "pri": 1, "seq": 8, "status": "open"}, {"agent": "a1", "id": "t1", "pri": 2, "seq": 9, "status": "resolved"}, {"agent": "a2", "id": "t9", "pri": 1, "seq": 10, "status": "open"}]}\n'},
        {'tickets.json': '{"tickets": [{"agent": "a1", "id": "t1", "status": "resolved"}, {"agent": "a1", "id": "t2", "status": "assigned"}, {"agent": "a1", "id": "t3", "status": "assigned"}, {"agent": "a2", "id": "t4", "status": "assigned"}, {"agent": "a3", "id": "t6", "status": "queued"}, {"agent": "a1", "id": "t7", "status": "queued"}, {"agent": "a2", "id": "t8", "status": "queued"}, {"agent": "a2", "id": "t9", "status": "queued"}]}\n'}),
    'confirm-tree-delivery': _record("train", "service", 'points-ledger-reversals',
        'Files accounts.json and ledger.json describe point balances and ledger entries. Collapse entries sharing an id, keeping the highest seq. Process entries by seq ascending, breaking equal seq by id ascending. Earn adds points. Spend deducts min(pts, balance): filled if fully deducted, partial if clamped above zero, failed if nothing is deducted. A reverse entry restores to its account the amount actually deducted by the spend it references; a reverse with a missing reference is ignored. Balances never go below zero. The state lists accounts in input order with final points, and entries in processing order, each holding only its id, applied amount, and status. Write the full state to ledger_state.json as one JSON line with recursively sorted keys, one space after commas and colons, and a trailing newline.',
        {'accounts.json': '{"accounts": [{"id": "u1", "points": 100}, {"id": "u2", "points": 0}, {"id": "u3", "points": 50}]}\n', 'ledger.json': '{"entries": [{"account": "u1", "id": "l1", "pts": 40, "seq": 1, "kind": "earn"}, {"account": "u1", "id": "l2", "pts": 200, "seq": 2, "kind": "spend"}, {"account": "u2", "id": "l3", "pts": 10, "seq": 3, "kind": "spend"}, {"account": "u3", "id": "l4", "pts": 60, "seq": 4, "kind": "earn"}, {"account": "u1", "id": "l5", "pts": 25, "seq": 5, "kind": "earn"}, {"account": "u3", "id": "l6", "pts": 110, "seq": 6, "kind": "spend"}, {"account": "u1", "id": "l7", "ref": "l2", "seq": 7, "kind": "reverse"}, {"account": "u2", "id": "l8", "pts": 30, "seq": 8, "kind": "earn"}, {"account": "u1", "id": "l9", "pts": 165, "seq": 9, "kind": "spend"}, {"account": "u3", "id": "l10", "ref": "l99", "seq": 10, "kind": "reverse"}]}\n'},
        {'ledger_state.json': '{"accounts": [{"id": "u1", "points": 0}, {"id": "u2", "points": 30}, {"id": "u3", "points": 0}], "entries": [{"applied": 40, "id": "l1", "status": "filled"}, {"applied": 140, "id": "l2", "status": "partial"}, {"applied": 0, "id": "l3", "status": "failed"}, {"applied": 60, "id": "l4", "status": "filled"}, {"applied": 25, "id": "l5", "status": "filled"}, {"applied": 110, "id": "l6", "status": "filled"}, {"applied": 140, "id": "l7", "status": "filled"}, {"applied": 30, "id": "l8", "status": "filled"}, {"applied": 165, "id": "l9", "status": "filled"}, {"applied": 0, "id": "l10", "status": "ignored"}]}\n'}),
}


_ROUND_TWO_TERMINAL = {
    'launch-blank-rows': _round_two_terminal('regional-revenue-threshold',
        'Report each region in sales.txt whose total revenue across all its records reaches at least 600. Each report line is the region, a single tab, then the total revenue as a plain integer, ordered by total revenue descending and, for equal totals, ascending region name, ending with exactly one trailing newline. The terminal accepts the five literal pipeline commands below. Select the pipeline that creates the required report.txt.\n\nawk \'{s[$1]+=$4} END{for(r in s) if(s[r]>=600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt\nawk \'{s[$1]+=$4} END{for(r in s) if(s[r]>600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt\nawk \'{s[$1]+=$3} END{for(r in s) if(s[r]>=600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt\nawk \'{s[$1]+=$4} END{for(r in s) if(s[r]>=600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1n -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt\nawk \'{s[$1]+=$4} END{for(r in s) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt',
        {'sales.txt': 'north widget 10 250\nnorth gadget 5 400\nsouth widget 8 900\nsouth gadget 2 150\neast widget 3 400\neast gadget 1 200\nwest widget 4 100\nwest gadget 6 450\nwest sprocket 2 350\ncentral widget 2 250\ncentral gadget 1 150\n'},
        'south\t1050\nwest\t900\nnorth\t650\neast\t600\n',
        ['awk \'{s[$1]+=$4} END{for(r in s) if(s[r]>=600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt', 'awk \'{s[$1]+=$4} END{for(r in s) if(s[r]>600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt', 'awk \'{s[$1]+=$3} END{for(r in s) if(s[r]>=600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt', 'awk \'{s[$1]+=$4} END{for(r in s) if(s[r]>=600) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1n -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt', 'awk \'{s[$1]+=$4} END{for(r in s) print s[r]"\\t"r}\' sales.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'{print $2"\\t"$1}\' > report.txt']),
    'leaf-size-highwater': _round_two_terminal('user-traffic-quota',
        'Report each user in logs.txt with at least three events. Each report line is the user\'s total bytes right-justified in a field of exactly eight space-padded characters, one space, then the username, ordered by total bytes descending and, for equal totals, ascending username, ending with exactly one trailing newline. The terminal accepts the five literal pipeline commands below. Select the pipeline that creates the required report.txt.\n\nawk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=3) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt\nawk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>3) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt\nawk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=3) printf "%-8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt\nawk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=3) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1n -k2,2 > report.txt\nawk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=2) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt',
        {'logs.txt': '2024-01-01 alice 120\n2024-01-02 bob 300\n2024-01-03 alice 80\n2024-01-04 carol 500\n2024-01-05 bob 100\n2024-01-06 alice 200\n2024-01-07 dave 50\n2024-01-08 carol 300\n2024-01-09 bob 200\n2024-01-10 dave 450\n'},
        '     600 bob\n     400 alice\n',
        ['awk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=3) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt', 'awk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>3) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt', 'awk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=3) printf "%-8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt', 'awk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=3) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1n -k2,2 > report.txt', 'awk \'{b[$2]+=$3;c[$2]++} END{for(u in b) if(c[u]>=2) printf "%8d %s\\n", b[u], u}\' logs.txt | sort -k1,1nr -k2,2 > report.txt']),
    'ledger-pair-swap': _round_two_terminal('department-hours-join',
        'Join employees.txt to hours.txt by employee id and report each department whose summed hours over all its employees\' entries reach at least 10. Every line uses two columns: the first left-justified in a field of exactly 6 characters, then exactly two spaces, then the value. The header line reads DEPT in column one and HOURS in column two; department lines follow in order of total hours descending and, for equal totals, ascending department name, ending with exactly one trailing newline. The terminal accepts the five literal pipeline commands below. Select the pipeline that creates the required report.txt.\n\nawk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>=10) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt\nawk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>1210) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt\nawk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>=10) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1n -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt\nawk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>=10) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-4s  %s\\n","DEPT","HOURS"}{printf "%-4s  %d\\n",$2,$1}\' > report.txt\nawk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt',
        {'employees.txt': '101 ann eng\n102 bob eng\n103 cid ops\n104 dee ops\n105 eve art\n106 fay art\n107 gus eng\n', 'hours.txt': '101 5\n102 3\n103 4\n104 6\n105 2\n106 2\n107 4\n103 3\n105 4\n'},
        'DEPT    HOURS\nops     13\neng     12\n',
        ['awk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>=10) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt', 'awk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>1210) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt', 'awk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>=10) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1n -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt', 'awk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) if(h[k]>=10) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-4s  %s\\n","DEPT","HOURS"}{printf "%-4s  %d\\n",$2,$1}\' > report.txt', 'awk \'NR==FNR{d[$1]=$3;next}{h[d[$1]]+=$2} END{for(k in h) print h[k]"\\t"k}\' employees.txt hours.txt | sort -t $\'\\t\' -k1,1nr -k2,2 | awk -F\'\\t\' \'BEGIN{printf "%-6s  %s\\n","DEPT","HOURS"}{printf "%-6s  %d\\n",$2,$1}\' > report.txt']),
}


def _terminal_records():
    for index, (slug, goal, contents, correct, alternative, expected) in enumerate(_TERMINAL_RUNBOOKS):
        if slug in _ROUND_TWO_TERMINAL:
            yield _ROUND_TWO_TERMINAL[slug]
            continue
        input_name, output_name = f"{slug}.txt", "report.txt"
        commands = tuple(
            f"export LC_ALL=C; cat {input_name} | {filter_} > {output_name}" for filter_ in (correct, alternative)
        )
        options = "\n".join(reversed(commands) if index % 2 else commands)
        statement = (
            f"Use the {input_name} export to {goal}. The terminal accepts the two literal pipeline "
            f"commands below. Select the pipeline that creates the required report.txt.\n\n{options}"
        )
        record = _record(
            "train" if index < 24 else "valid", "terminal", slug, statement,
            {input_name: contents}, {output_name: expected}, commands=commands,
        )
        record["public"]["workspace"]["tools"].remove("write_file")
        yield record


# The service records describe local state transitions with no service or network credentials.
_SERVICES = (
    ("confirm-tree-delivery", "Mark the delivered order elm-4 as received and roll its open quantity into "
     "received. Leave cedar-3 pending.",
     {"cedar-3": {"received": 0, "remaining": 8, "status": "pending"},
      "elm-4": {"received": 1, "remaining": 3, "status": "partial"}},
     {"cedar-3": {"received": 0, "remaining": 8, "status": "pending"},
      "elm-4": {"received": 4, "remaining": 0, "status": "received"}}),
    ("calendar-cutoff", "Trim confirmed office hours after day 23, keeping day 23 and earlier in the original order. "
     "Keep the cancellations list on record.",
     {"cancelled": [18], "confirmed": [20, 22, 23, 24, 28]}, {"cancelled": [18], "confirmed": [20, 22, 23]}),
    ("staging-release-asset", "Promote staging to current and keep the previous current as rollback. "
     "Clear staging to JSON null after moving it.",
     {"current": "v14", "rollback": "v13", "staging": "v16"},
     {"current": "v16", "rollback": "v14", "staging": None}),
    ("borrower-payment", "Record a six-unit credit against member P81's outstanding loan charges. "
     "Excess credit stays in the member's credit field.",
     {"members": {"P81": {"credit": 2, "due": 4}, "R37": {"credit": 0, "due": 7}}},
     {"members": {"P81": {"credit": 4, "due": 0}, "R37": {"credit": 0, "due": 7}}}),
    ("floor-box-routing", "Move the next package from receiving to the lower queue. A receiving queue "
     "dispatches from its front and a lower queue takes new packages at its back.",
     {"lower": ["B8"], "receiving": ["C5", "C3", "A2"], "upper": ["D1"]},
     {"lower": ["B8", "C5"], "receiving": ["C3", "A2"], "upper": ["D1"]}),
    ("wayfinding-titles", "Rename the public display title for junction J5 to South stairs while keeping the "
     "junction keys and all routing fields.",
     {"J5": {"label": "South ramp", "next": "J4"}, "J9": {"label": "North doors", "next": "J1"}},
     {"J5": {"label": "South stairs", "next": "J4"}, "J9": {"label": "North doors", "next": "J1"}}),
    ("seasonal-tags", "Add the spring tag to each active event once. Preserve tag order and put any new spring "
     "tag at the end. Keep inactive event tags untouched.",
     {"a": {"active": True, "tags": ["music"]}, "b": {"active": True, "tags": ["spring"]},
      "c": {"active": False, "tags": ["food"]}},
     {"a": {"active": True, "tags": ["music", "spring"]}, "b": {"active": True, "tags": ["spring"]},
      "c": {"active": False, "tags": ["food"]}}),
    ("curbside-arrival", "Check in pickup C12 and add the current tick as its arrival tick. Keep the clock "
     "and prior check-in time for A4.",
     {"clock": 18, "pickups": {"A4": {"arrival": 13, "checked_in": True},
                              "C12": {"arrival": None, "checked_in": False}}},
     {"clock": 18, "pickups": {"A4": {"arrival": 13, "checked_in": True},
                              "C12": {"arrival": 18, "checked_in": True}}}),
    ("cabinet-rotate-stock", "Rotate stock for cabinet L. Move its oldest carton, currently first, to the end. "
     "Leave cabinet R as it is.",
     {"L": ["C7", "C9", "D1"], "R": ["C2", "D0"]}, {"L": ["C9", "D1", "C7"], "R": ["C2", "D0"]}),
    ("bench-test-counter", "Log the latest bench result as pass. Reset consecutive_errors and increment passes "
     "while preserving the total failures.",
     {"consecutive_errors": 2, "failures": 4, "last": "fail", "passes": 17},
     {"consecutive_errors": 0, "failures": 4, "last": "pass", "passes": 18}),
    ("warranty-transfer", "Transfer the completed repair R8 from retail to depot. Change owner and append "
     "depot to the existing owner history.",
     {"R2": {"history": ["retail"], "owner": "retail"}, "R8": {"history": ["intake", "retail"], "owner": "retail"}},
     {"R2": {"history": ["retail"], "owner": "retail"},
      "R8": {"history": ["intake", "retail", "depot"], "owner": "depot"}}),
    ("harbor-slip-exchange", "Swap vessel assignments Aster and Vega. Each vessel takes the other's slip; "
     "the utility slip keeps its assignment.",
     {"slips": {"T1": "Aster", "T2": "workboat", "T3": "Vega"}},
     {"slips": {"T1": "Vega", "T2": "workboat", "T3": "Aster"}}),
    ("loom-maintenance", "Reset the service interval on the yellow loom. Store the current cycle value "
     "as serviced_at and set maintenance_due to 50 cycles after that.",
     {"yellow": {"cycles": 182, "maintenance_due": 180, "serviced_at": 130}},
     {"yellow": {"cycles": 182, "maintenance_due": 232, "serviced_at": 182}}),
    ("work-order-reopen", "Reopen inspection 40. Move 40 from closed to the front of open and set the "
     "review_required list to include 40 at its end if it is absent.",
     {"closed": [11, 40, 55], "open": [60, 61], "review_required": [31]},
     {"closed": [11, 55], "open": [40, 60, 61], "review_required": [31, 40]}),
    ("consolidate-demo-spaces", "Consolidate pod south into pod north. Merge their equipment counts by name, "
     "remove south, and keep hall separate.",
     {"hall": {"mic": 1}, "north": {"display": 1, "mic": 2}, "south": {"lamp": 2, "mic": 3}},
     {"hall": {"mic": 1}, "north": {"display": 1, "lamp": 2, "mic": 5}}),
    ("desk-hours-exception", "Add a closure for day 17 from minute 600 through minute 660. Keep the "
     "existing closure and write entries in ascending day order with matching day, end, and start keys.",
     {"closures": [{"day": 19, "end": 780, "start": 720}]},
     {"closures": [{"day": 17, "end": 660, "start": 600}, {"day": 19, "end": 780, "start": 720}]}),
    ("edition-inventory-lock", "Reserve three of edition E8's available copies. Move the units into reserved "
     "and set locked to true if availability falls to zero.",
     {"E8": {"available": 3, "locked": False, "reserved": 1}, "E9": {"available": 7, "locked": False, "reserved": 0}},
     {"E8": {"available": 0, "locked": True, "reserved": 4}, "E9": {"available": 7, "locked": False, "reserved": 0}}),
    ("dye-set-lifecycle", "Mark the finished red set as stored and copy the active batch ID into "
     "last_stored. Clear the red batch ID to null when stored.",
     {"red": {"batch": "D12", "last_stored": "D11", "state": "drying"}, "violet": {"batch": "D14", "state": "mixed"}},
     {"red": {"batch": None, "last_stored": "D12", "state": "stored"}, "violet": {"batch": "D14", "state": "mixed"}}),
    ("bike-slot-check", "Slots can be added only when a reservation ends before or at the next start. "
     "Add 105 through 110 to dock C if eligible, then keep entries sorted by start times.",
     {"C": [[80, 105], [112, 121]], "D": [[102, 116]]}, {"C": [[80, 105], [105, 110], [112, 121]], "D": [[102, 116]]}),
    ("equipment-queue-resolution", "Approve RG2, reject RG3, and leave all other requests pending. Add a "
     "resolved entry for each changed request, using id and status keys and the labels approved and rejected.",
     {"pending": ["RG1", "RG2", "RG3", "RG5"], "resolved": []},
     {"pending": ["RG1", "RG5"], "resolved": [{"id": "RG2", "status": "approved"}, {"id": "RG3", "status": "rejected"}]}),
    ("evaporation-bucket-rollover", "Take the oldest reading out of the fixed-size series, append the "
     "incoming reading, and clear incoming to null.",
     {"incoming": 4, "series": [17, 13, 10]}, {"incoming": None, "series": [13, 10, 4]}),
    ("bird-count-amendment", "For the north blind, replace the heron count with 4, delete the obsolete swan "
     "key, and add 2 to the existing ibis count.",
     {"north": {"heron": 7, "ibis": 4, "swan": 0}, "south": {"ibis": 2}},
     {"north": {"heron": 4, "ibis": 6}, "south": {"ibis": 2}}),
)


_SERVICE_CLOCKS = (
    ("museum-display-clock", "museum display", 9, "lamps.json", {"scene": "entry"}, {"scene": "day"},
     "signage.json", {"board": "welcome"}, {"board": "closing"}),
    ("irrigation-controller-clock", "garden controller", 12, "north.json", {"valve": "closed"}, {"valve": "open"},
     "south.json", {"valve": "open"}, {"valve": "closed"}),
    ("book-desk-clock", "library hold desk", 18, "pickup.json", {"status": "in transit"}, {"status": "available"},
     "return.json", {"status": "on shelf"}, {"status": "reshelved"}),
)


def _json(value):
    return json.dumps(value, sort_keys=True) + "\n"


def _service_records():
    for index, (slug, task, before, after) in enumerate(_SERVICES):
        if slug in _ROUND_TWO_SERVICE:
            yield _ROUND_TWO_SERVICE[slug]
            continue
        filename = f"{slug}.json"
        statement = (
            f"{task} Apply the change to {filename} in this simulated service. "
            "Write the full state as one JSON line with recursively sorted keys, one space after commas and "
            "colons, and a trailing newline."
        )
        yield _record(
            "train" if index < 17 else "valid", "service", slug, statement,
            {filename: _json(before)}, {filename: _json(after)},
        )
    for index, (slug, service, target, first, before, after, second, future_before, future_after) in enumerate(
        _SERVICE_CLOCKS
    ):
        files = {first: _json(before), second: _json(future_before)}
        reference = {first: _json(after), second: _json(future_before)}
        record = _record(
            "train" if index < 2 else "valid", "service", slug,
            f"Advance the simulated clock for the {service} from tick 0 to tick {target}. "
            f"The {first} transition is due then. The {second} transition is due at tick {target + 1}.",
            files, reference,
        )
        fixture = record["public"]["workspace"]
        fixture["tools"] = ["list_files", "read_file", "advance_time"]
        fixture["schedule"] = [
            {"at": target, "path": first, "content": _json(after)},
            {"at": target + 1, "path": second, "content": _json(future_after)},
        ]
        yield record


_ARTIFACTS = (
    ("volunteer-roles-card", {"brief.txt": "Ken registered for floor setup. Dora and Eric share check-in. Lia is backup.\n"},
     "Create roles.txt with one line per role in order setup, check-in, backup. Use role= followed by the volunteer "
     "names, preserving notes order and joining shared names with /.",
     {"roles.txt": "setup=Ken\ncheck-in=Dora/Eric\nbackup=Lia\n"}),
    ("gallery-object-labels", {"objects.txt": "1978 Bowl / N. Chen\n1963 Veil / R. Chin\n"},
     "Create labels.txt. Sort by year and use Title (YEAR) — Artist, with a single space on each side of the em dash.",
     {"labels.txt": "Veil (1963) — R. Chin\nBowl (1978) — N. Chen\n"}),
    ("river-sensor-memo", {"shift.txt": "North cold 7°C; south steady 10°C; west offline; east steady 9°C.\n"},
     "Create readings.txt for online sensors only. Each line is name: temperature with no unit. Sort warmest first.",
     {"readings.txt": "south: 10\neast: 9\nnorth: 7\n"}),
    ("field-kitchen-order", {"order.txt": "Batch feeds 6. Base is 300g rice, 90g peas, 1 pinch salt. Make for 18.\n"},
     "Write shopping.txt with one line per ingredient in the listed order. Format rice and peas as name=Ng "
     "and the salt line as salt=Npinch where N is the scaled whole-number amount.",
     {"shopping.txt": "rice=900g\npeas=270g\nsalt=3pinch\n"}),
    ("notice-color-key", {"sign-layout.txt": "Gray at left, moss at right, ochre center. Moss means open, "
                           "ochre means pause, gray means closed.\n"},
     "Write legend.csv with header position,color,state. List positions left, center, right using lowercase colors.",
     {"legend.csv": "position,color,state\nleft,gray,closed\ncenter,ochre,pause\nright,moss,open\n"}),
    ("locker-printed-kits", {"staff.txt": "B1 Noor, B2 Deon, B3 Eva\n", "keys.txt": "B3 orange; B1 sage; B2 teal\n"},
     "Write key-cards.txt listing the staff member and color on each line as Name/color. Follow increasing locker number.",
     {"key-cards.txt": "Noor/sage\nDeon/teal\nEva/orange\n"}),
    ("planting-label-prep", {"tray.txt": "dill N\nsage Y\nbasil Y\nmint N\nthyme Y\n"},
     "Write germination.txt as lowercase plant names joined by +, using only Y rows and sorting alphabetically.",
     {"germination.txt": "basil+sage+thyme\n"}),
    ("marquee-cast-list", {"reschedule.txt": "Matinee replaced by dusk show. Opening set by Olin. "
                           "Feature by Sara, closing set by Miki.\n"},
     "Write marquee.txt with opening, feature, and closing performers in displayed order. Use "
     "the labels OPEN, FEATURE, and CLOSE followed by a space and the performer's uppercase name.",
     {"marquee.txt": "OPEN OLIN\nFEATURE SARA\nCLOSE MIKI\n"}),
    ("book-festival-map", {"map.txt": "Fiction is one floor above reception, reception is ground. "
                           "Poetry is one floor below fiction. Comics is above fiction by one floor.\n"},
     "Write floorplan.txt listing the three genres as Genre = N. Use ground floor 0 and list them by ascending floor.",
     {"floorplan.txt": "Poetry = 0\nFiction = 1\nComics = 2\n"}),
    ("fabric-offcut-inserts", {"pieces.txt": "A 18cm silk\nD 43cm linen\nE 21cm felt\nB 22cm linen\n"},
     "Write remnant-tags.txt for cuts at least 22cm, smallest size first. Format each as code:material.",
     {"remnant-tags.txt": "B:linen\nD:linen\n"}),
    ("bench-rack-warnings", {"status.txt": "bay A 12 load / cap 12\nbay B 9 load / cap 8\nbay C 7 load / cap 5\n"},
     "Create alerts.csv with header bay,over. Include only bays above capacity, listing overload quantity "
     "and sorting most overloaded first.",
     {"alerts.csv": "bay,over\nC,2\nB,1\n"}),
    ("garden-board-grid", {"plots.txt": "top left chard; bottom right leeks; top right empty; bottom left dill\n"},
     "Create beds.txt as two rows with left and right cells separated by one space. Use - for empty cells.",
     {"beds.txt": "chard -\ndill leeks\n"}),
    ("union-board-mandate", {"ballot.txt": "minutes approve 13 oppose 1; notice approve 5 oppose 9; "
                            "budget approve 7 oppose 7\n"},
     "Create motion-results.txt in the given motion order, one line each as name outcome, using PASS only when "
     "approve exceeds oppose and FAIL in all other cases.",
     {"motion-results.txt": "minutes PASS\nnotice FAIL\nbudget FAIL\n"}),
    ("water-bottle-picklist", {"kits.txt": "North kit contains cap x3 and bottle x3. Starter contains sleeve x1 "
                               "and bottle x1. Ship one North and two Starter.\n"},
     "Write pick.csv with item,quantity. Consolidate quantities and sort by item name.",
     {"pick.csv": "item,quantity\nbottle,5\ncap,3\nsleeve,2\n"}),
    ("municipal-light-codes", {"issues.txt": "broken: apple/7; working: birch/2; broken: cedar/14; broken: apple/9\n"},
     "Write dispatch.txt. Use only broken entries, one line per street in alphabetical order. After the street write "
     "one colon and the lamp IDs in ascending numeric order, separated by commas and no spaces.",
     {"dispatch.txt": "apple:7,9\ncedar:14\n"}),
    ("travel-arrival-board", {"today.txt": "17:10 VAN 23; 17:06 WALK IN; 16:38 BUS 15\n"},
     "Produce board.txt for arrivals after 16:45 ordered latest last. Display time followed by the entire remaining "
     "label verbatim, with one separating space.",
     {"board.txt": "17:06 WALK IN\n17:10 VAN 23\n"}),
    ("mobile-exhibit-return-address", {"exhibit.txt": "Departure desk opens at 08:00. Delivery address is Bay 4 "
                                        "at Birch Depot in Elmsford. Old address was Dock 8 in Oak Ferry.\n"},
     "Write address.txt as three lines in mailing order bay, depot, town, with the exact names from the current address.",
     {"address.txt": "Bay 4\nBirch Depot\nElmsford\n"}),
    ("accessibility-caption-cues", {"audio.txt": "09:01 soft knock\n08:54 wind gust\n09:14 cymbal\n"},
     "Create captions.txt in chronological order. Use time then a space then the sound description in square brackets.",
     {"captions.txt": "08:54 [wind gust]\n09:01 [soft knock]\n09:14 [cymbal]\n"}),
    ("coastal-phase-codes", {"survey.txt": "Dover returning; Filey offline; Gower active; Cromer active\n"},
     "Produce two plain-text manifests. Active place names belong in active.txt. Every other place belongs in "
     "other.txt. Sort each manifest alphabetically with one name per line and keep the names' casing.",
     {"active.txt": "Cromer\nGower\n", "other.txt": "Dover\nFiley\n"}),
    ("community-room-totals", {"rooms.txt": "Blue holds 16. Green holds 19. Red holds 13.\n",
                               "roster.txt": "Red 12\nBlue 18\nGreen 7\n"},
     "Write excess.txt for rooms assigned more people than capacity. Format each entry as room:overage in alphabetical order.",
     {"excess.txt": "Blue:2\n"}),
    ("carousel-instruction-strip", {"sequence.txt": "demo, story, craft, prep. On the new strip prep starts the "
                                      "sequence and the other cards retain their relative order.\n"},
     "Write strip.txt as a single line of card names in new order separated by > with no spaces.",
     {"strip.txt": "prep>demo>story>craft\n"}),
    ("orchard-box-packing", {"boxes.txt": "A: 3 Gala and 4 Fuji; B: 6 Pink Lady; C: 4 Gala and 1 Fuji.\n"},
     "Write pick.txt as one line per variety in alphabetical order. Use variety name followed by a colon and "
     "the combined count, with a single space after the colon.",
     {"pick.txt": "Fuji: 5\nGala: 7\nPink Lady: 6\n"}),
    ("fabric-dye-timer", {"recipe.txt": "salt when clock starts, pigment after 4 minutes, stir 2 minutes after "
                          "pigment, lift 3 minutes after stir\n"},
     "Write timer.csv with header minute,step and absolute minute numbers from clock start. "
     "Use the step words salt, pigment, stir, lift in chronological order.",
     {"timer.csv": "minute,step\n0,salt\n4,pigment\n6,stir\n9,lift\n"}),
    ("sketchboard-rotation-note", {"sketch.txt": "Frame [H, I, M, N, X]; remove I, insert Q immediately before N, "
                                      "then place X first.\n"},
     "Write order.txt with exactly one label per line in final frame order.",
     {"order.txt": "X\nH\nM\nQ\nN\n"}),
    ("illustrator-handoff", {"render.txt": "panels A and C done, B still needs wash, D still needs trim, "
                             "and E needs both wash and trim\n"},
     "Write unfinished.md as plain Markdown task checkboxes, one per unfinished panel in letter order. "
     "Use '- [ ] Panel X: action' for each line, with 'wash and trim' for two actions.",
     {"unfinished.md": "- [ ] Panel B: wash\n- [ ] Panel D: trim\n- [ ] Panel E: wash and trim\n"}),
)


def _artifact_records():
    for index, (slug, source, task, output) in enumerate(_ARTIFACTS):
        yield _record(
            "train" if index < 19 else "valid", "artifact", slug,
            f"{task} End every output line with a newline.", source, output,
        )


def _live_research_records():
    status_query = "IANA HTTP status code registry 425 429 451 RFC references"
    status = _record(
        "train", "artifact", "registry-incident-crosswalk",
        f"Use search_web with '{status_query}' to find the RFC for each status in incidents.tsv. "
        "Keep only active incidents and keep only the highest revision for each name before filtering. "
        "Write crosswalk.csv with header name,status,rfc and sort by numeric status then name. "
        "Use only the numeric RFC ID and end every line with a newline.",
        {"incidents.tsv": "elm 1 425 active\nfir 1 429 active\nelm 2 451 active\n"
                          "oak 1 451 active\noak 2 451 closed\nash 1 425 active\n"},
        {"crosswalk.csv": "name,status,rfc\nash,425,8470\nfir,429,6585\nelm,451,7725\n"},
    )
    si_query = "NIST exact SI defining constants Planck constant elementary charge Avogadro constant"
    lab = _record(
        "train", "service", "si-calibration-register",
        f"Use search_web with '{si_query}' to check the exact current coefficients and powers of ten. "
        "Fill the null slots for h, e, and N_A in calibration.json. Use a string with all coefficient digits "
        "including internal zeros and a signed integer decimal exponent. Preserve the batch and its status. "
        "Write one JSON line with sorted keys at every level, one space after commas and colons, and a newline.",
        {"calibration.json": _json({"N_A": None, "e": None, "h": None, "batch": {"name": "olive", "status": "open"}})},
        {"calibration.json": _json({
            "N_A": {"coefficient": "6.02214076", "exponent": 23},
            "e": {"coefficient": "1.602176634", "exponent": -19},
            "h": {"coefficient": "6.62607015", "exponent": -34},
            "batch": {"name": "olive", "status": "open"},
        })},
    )
    for record, query in ((status, status_query), (lab, si_query)):
        fixture = record["public"]["workspace"]
        fixture["tools"].append("search_web")
        fixture["web_search"] = {"queries": [query]}
        yield record


def authored_workspaces(*, live_search=False) -> Iterator[dict]:
    """Yield independently authored workspaces, with separate public and private fields."""
    yield from _repository_records()
    yield from _terminal_records()
    replaced = {"authored:confirm-tree-delivery", "authored:water-bottle-picklist"} if live_search else set()
    for records in (_service_records(), _artifact_records()):
        yield from (record for record in records if record["public"]["problem_id"] not in replaced)
    if live_search:
        yield from _live_research_records()
    for family, tasks in SYNTHETIC_WORKSPACES.items():
        for build in tasks:
            slug, statement, files, reference, *search = build()
            record = _record("train", family, slug, statement, files, reference)
            if search:
                fixture = record["public"]["workspace"]
                fixture["tools"].append("search_catalog")
                fixture["search_documents"] = search[0]
            yield record
