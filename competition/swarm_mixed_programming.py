"""Original scientific and contest programming problems with independent input cases."""

from dataclasses import dataclass
from textwrap import dedent

_NUMERICAL_OUTPUT = " The output is checked with an absolute error of 1e-6 or a relative error of 1e-6."


def _test_case(inputs_and_output):
    stdin, stdout = inputs_and_output
    return {"input": stdin + "\n", "output": stdout + "\n"}


@dataclass(frozen=True)
class _Problem:
    slug: str
    statement: str
    solution: str
    public: tuple[str, str]
    private: tuple[tuple[str, str], ...]
    fresh: str

    def record(self, family, split):
        problem_id = f"authored:{self.slug}"
        format_output = 'print(f"{answer:.14e}")' if family == "scientific" else "print(answer)"
        statement = self.statement + (_NUMERICAL_OUTPUT if family == "scientific" else "")
        reference = (
            "import sys\n\n\n"
            + dedent(self.solution).strip()
            + f"\n\n\nanswer = solve(sys.stdin.read().split())\n{format_output}\n"
        )

        return {
            "split": split,
            "public": {
                "problem_id": problem_id,
                "family": family,
                "statement": statement,
                "public_tests": [_test_case(self.public)],
            },
            "private": {
                "problem_id": problem_id,
                "private_tests": [_test_case(pair) for pair in self.private],
                "reference": reference,
                "fresh_inputs": [self.fresh + "\n"],
            },
        }


_SCIENTIFIC_TRAIN = (
    _Problem(
        "thermocouple-lag",
        "A thermocouple starts at temperature T. Its time constant tau is positive. A controller switches the "
        "surrounding temperature between segments. Read n, T and tau, then n pairs of segment duration d and "
        "surrounding temperature A. Over one segment the sensor temperature changes from x to "
        "A + (x-A) exp(-d/tau). Use each pair in order and print the final temperature. The durations are "
        "nonnegative, and 0 <= n <= 1000.",
        """
        from math import exp

        def solve(words):
            _, temp, tau, *segments = map(float, words)
            for duration, ambient in zip(segments[::2], segments[1::2]):
                temp = ambient + (temp - ambient) * exp(-duration / tau)
            return temp
        """,
        ("1 0 1\n1 10", "6.32120558828558"),
        (("0 -9 3", "-9.0"), ("2 0 1\n1 10\n1 0", "2.3254415793483")),
        "3 28 2\n0 -5\n3 12\n1 41",
    ),
    _Problem(
        "hysteresis-heater-sum",
        "A heater-controlled chamber is simulated over discrete steps. The input is: two positive "
        "reals L and H with L < H (the lower and upper temperature thresholds), a real S (the sum "
        "threshold), an integer n (0 <= n <= 2000), and then n positive reals t_1..t_n, the measured "
        "temperatures. The heater starts OFF. At each step i the state may switch: if the heater is "
        "OFF and t_i < L it turns ON; if the heater is ON and t_i > H it turns OFF; otherwise the "
        "state is unchanged. Comparisons are strict, so a temperature exactly equal to L or H never "
        "causes a switch. After the state update, the effective temperature e_i = t_i + 3 if the "
        "heater is ON, otherwise e_i = t_i. Let T = e_1 + ... + e_n. The output is 1.1*T if "
        "T > S, otherwise 0.9*T; if n = 0 then T = 0 and the output is 0.0. Hysteresis means the "
        "state depends on the full history, not just the current temperature.",
        """
        def solve(words):
            low, high, total, n = float(words[0]), float(words[1]), float(words[2]), int(words[3])
            readings = [float(w) for w in words[4:4 + n]]
            on, effective = False, 0.0
            for t in readings:
                if not on and t < low:
                    on = True
                elif on and t > high:
                    on = False
                effective += t + (3.0 if on else 0.0)
            if n == 0:
                return 0.0
            return effective * 1.1 if effective > total else effective * 0.9
        """,
        ("10 20 100 3 5 15 25", "45.9"),
        (("10 20 0 1 10", "11.0"), ("10 20 5 0", "0.0")),
        "8 16 50 4 1 9 20 3",
    ),
    _Problem(
        "sonar-ray-crossing",
        "A sonar ray crosses planar water layers at an angle to the vertical. Normalize each layer speed "
        "against the speed in the first layer. Read n (1..200), the launch angle in degrees in [0,89], "
        "then n pairs of positive thickness and speed. Refraction preserves p = sin(launch angle)/first speed. "
        "For speed c the horizontal displacement across thickness h is h*p*c/sqrt(1-(p*c)^2). "
        "Print the total displacement, or -1 if any layer has p*c >= 1. Each p*c is either exactly 1 "
        "or differs from 1 by at least 1e-9.",
        """
        from math import radians, sin, sqrt

        def solve(words):
            _, angle, *layers = map(float, words)
            ray = sin(radians(angle)) / layers[1]
            displacement = 0.0
            for h, c in zip(layers[::2], layers[1::2]):
                slope = ray * c
                if slope >= 1 - 1e-12:
                    return -1.0
                displacement += h * slope / sqrt(1 - slope * slope)
            return displacement
        """,
        ("2 45\n10 70\n5 70", "15.0"),
        (("3 0\n2 10\n5 70\n3 21", "0.0"), ("2 60\n10 20\n5 30", "-1.0"), ("2 30\n5 10\n4 20", "-1.0")),
        "2 30\n7 40\n3 55",
    ),
    _Problem(
        "aperture-fog-exposure",
        "An imaging chamber logs contiguous exposure segments. For each duration t, source intensity b "
        "and optical depth d, the sensor receives t*b*exp(-d) energy. Read n (1..300) followed by n "
        "triples t b d, all nonnegative real values with at least one positive duration. Print the "
        "mean intensity received across the full exposure, including dark intervals.",
        """
        from math import exp

        def solve(words):
            data = list(map(float, words[1:]))
            duration = sum(data[::3])
            energy = sum(t * b * exp(-d) for t, b, d in zip(data[::3], data[1::3], data[2::3]))
            return energy / duration
        """,
        ("2\n2 3 0\n1 8 0", "4.666666666666667"),
        (("2\n4 10 1\n0 999 0", "3.67879441171442"), ("2\n1 0 2\n1 6 2", "0.406005849709838")),
        "3\n2.5 4 1.3\n5 0 0\n0.3 87 3",
    ),
    _Problem(
        "inclinometer-plane-gradient",
        "A terrain station maintains a surface z = a*x + b*y + c with three height readings at "
        "noncollinear locations. Read three lines of x y z coordinates. Their determinant has magnitude "
        "at least 0.01. Compute and print the magnitude sqrt(a*a+b*b) of the surface gradient. All "
        "coordinates are real numbers in [-1000,1000].",
        """
        from math import hypot

        def solve(words):
            x0, y0, z0, x1, y1, z1, x2, y2, z2 = map(float, words)
            dx1, dy1, dz1 = x1 - x0, y1 - y0, z1 - z0
            dx2, dy2, dz2 = x2 - x0, y2 - y0, z2 - z0
            determinant = dx1 * dy2 - dx2 * dy1
            return hypot(dz1 * dy2 - dz2 * dy1, dx1 * dz2 - dx2 * dz1) / abs(determinant)
        """,
        ("0 0 4\n1 0 7\n0 1 8", "5.0"),
        (("3 1 1\n3 -1 1\n9 5 1", "0.0"), ("2 1 0\n1 4 -9\n5 2 10", "4.254409477236529")),
        "1 3 1\n-1 4 8\n2 6 0",
    ),
    _Problem(
        "stage-mass-centroid",
        "A balance table carries point calibration weights along a single rail. Read n (1..500) followed "
        "by n pairs of signed rail position x and positive mass m. Print the square root of the "
        "mass-weighted mean squared distance to the loaded table's center of mass. Ignore the mass "
        "of the unloaded table.",
        """
        from math import fsum, sqrt

        def solve(words):
            positions = list(map(float, words[1::2]))
            masses = list(map(float, words[2::2]))
            mass = fsum(masses)
            center = fsum(x * m for x, m in zip(positions, masses)) / mass
            return sqrt(fsum(m * (x - center) ** 2 for x, m in zip(positions, masses)) / mass)
        """,
        ("2\n2 1\n6 1", "2.0"),
        (("1\n-80 3", "0.0"), ("2\n-1 3\n7 1", "3.464101615137754")),
        "3\n10001 2\n9999 4\n10002 1",
    ),
    _Problem(
        "reef-dye-mass",
        "A calibration uses a tank of water containing dissolved dye. Read n, the initial positive "
        "tank volume V and initial dye concentration C. Each of the next n lines gives drain volume r "
        "then refill volume a and refill concentration b. Drain r units of the well-mixed tank, then add a "
        "units at concentration b. The drain may empty the tank, but the volume after each refill is "
        "positive. Print the final dye concentration. There are 0..1000 operations.",
        """
        def solve(words):
            _, volume, concentration, *data = map(float, words)
            for drain, refill, new_concentration in zip(data[::3], data[1::3], data[2::3]):
                remaining = volume - drain
                volume = remaining + refill
                concentration = (remaining * concentration + refill * new_concentration) / volume
            return concentration
        """,
        ("1 10 4\n5 10 1", "2.0"),
        (("2 10 5\n10 5 0\n0 5 4", "2.0"), ("0 4 8", "8.0")),
        "3 7 4\n4 2 9\n1 0 7\n3 3 2",
    ),
    _Problem(
        "pendulum-precision-average",
        "A lab has multiple independent estimates of a pendulum period. Read n (1..1000) then n pairs "
        "T and sigma giving a measured period and a strictly positive standard uncertainty. Use the "
        "precision-weighted mean of the periods, where precision is 1/(sigma*sigma). Print that mean.",
        """
        def solve(words):
            observations = list(map(float, words[1:]))
            weighted_sum = 0.0
            precision_total = 0.0
            for period, sigma in zip(observations[::2], observations[1::2]):
                precision = 1 / (sigma * sigma)
                weighted_sum += precision * period
                precision_total += precision
            return weighted_sum / precision_total
        """,
        ("2\n2 1\n8 2", "3.2"),
        (("1\n3.4 0.003", "3.4"), ("3\n2 2\n10 2\n6 0.1", "6.0")),
        "3\n1.9 0.04\n2.02 0.1\n1.98 0.02",
    ),
    _Problem(
        "milling-tool-chord",
        "A cutting head travels counterclockwise around a circle of radius r from heading a to heading b "
        "in degrees. Angles may be negative or larger than 360 and the sweep is the unique change in "
        "[0,360) that reaches b from a. Read r, a and b. Report the area bounded by the traversed arc "
        "and the chord between its endpoints. The head remains stationary when the headings coincide.",
        """
        from math import radians, sin

        def solve(words):
            radius, start, stop = map(float, words)
            theta = radians((stop - start) % 360)
            return radius * radius * (theta - sin(theta)) / 2
        """,
        ("2 0 180", "6.283185307179586"),
        (("3 -10 350", "0.0"), ("1 90 0", "2.856194490192345")),
        "7 300 410",
    ),
    _Problem(
        "spring-network-calibration",
        "A test rig consists of parallel banks connected in series. Every bank has positive spring "
        "stiffnesses k whose sum is the stiffness of the bank. Across the series chain, the "
        "compliances (reciprocals of bank stiffness) add. Read n (1..100) then one line per bank "
        "with its positive number of springs followed by their stiffnesses. Print the stiffness "
        "of the complete rig.",
        """
        def solve(words):
            values = iter(words[1:])
            compliance = 0.0
            for count in values:
                compliance += 1 / sum(float(next(values)) for _ in range(int(count)))
            return 1 / compliance
        """,
        ("2\n2 3 5\n1 8", "4.0"),
        (("1\n3 2 1 7", "10.0"), ("3\n1 1\n2 10 40\n1 100", "0.970873786407767")),
        "3\n2 1 2\n2 3 4\n1 9",
    ),
    _Problem(
        "reactor-sequenced-dose",
        "A batch reactor starts at temperature T0 and runs a schedule of steps until the input ends. A "
        "step is one of: set T, which instantly makes the temperature T; hold m, which keeps the current "
        "temperature for m minutes; or ramp T m, which moves the temperature linearly from its current "
        "value to T over m minutes. Durations are nonnegative reals. A dose meter integrates the square "
        "of the temperature excess over 100 degrees, counting only the part above 100, across the whole "
        "schedule. Read T0, then the steps. Print the integrated dose.",
        """
                def solve(words):
                    temperature = float(words[0])
                    exposure = 0.0
                    index = 1
                    while index < len(words):
                        kind = words[index]
                        index += 1
                        if kind == "set":
                            temperature = float(words[index])
                            index += 1
                        elif kind == "hold":
                            minutes = float(words[index])
                            index += 1
                            hot = max(0.0, temperature - 100.0)
                            exposure += minutes * hot * hot
                        else:
                            target, minutes = float(words[index]), float(words[index + 1])
                            index += 2
                            low, high = temperature - 100.0, target - 100.0
                            if minutes > 0:
                                if low >= 0.0 and high >= 0.0:
                                    exposure += minutes * (low * low + low * high + high * high) / 3.0
                                elif low > 0.0 and high < 0.0:
                                    crossing = minutes * low / (low - high)
                                    exposure += crossing * low * low / 3.0
                                elif low < 0.0 and high > 0.0:
                                    crossing = minutes * -low / (high - low)
                                    exposure += (minutes - crossing) * high * high / 3.0
                            temperature = target
                    return exposure

        """,
        ("90\nset 110\nhold 5\nramp 120 10\nset 95\nhold 3", "2833.3333333333"),
        (("120\nhold 2\nset 130\nhold 1", "1700.0"), ("100\nramp 150 10\nramp 90 10", "15277.777777778")),
        "80\nramp 130 10\nhold 0\nset 80\nramp 82 5",
    ),
    _Problem(
        "polarizer-train",
        "A beam begins unpolarized with nonnegative intensity I. The first ideal polarizer transmits "
        "half of I and aligns the beam to its axis. Every later polarizer transmits cos(delta)^2 "
        "of the preceding intensity, with delta measured from the immediately preceding axis. Read "
        "n (0..500) and I followed by n real axis angles in degrees. Print the final beam intensity.",
        """
        from math import cos, radians

        def solve(words):
            _, power, *angles = map(float, words)
            if angles:
                power /= 2
            for before, after in zip(angles, angles[1:]):
                power *= cos(radians((after - before) % 180)) ** 2
            return power
        """,
        ("3 16\n0 45 90", "2.0"),
        (("0 20", "20.0"), ("2 9\n-30 60", "0.0")),
        "4 31\n10 190 225 281",
    ),
    _Problem(
        "saturating-tank-drain",
        "A tank receives inflows over discrete steps and drains under two regimes. The input is: "
        "positive reals C (capacity), D (drain regime threshold), R and r with r < R (large and "
        "small drain amounts), an integer n (0 <= n <= 2000), then n positive reals a_1..a_n (inflow "
        "volumes). The tank volume v starts at 0. At each step i, first add the inflow: v = min(v + "
        "a_i, C). Then drain: if v > D strictly, subtract R; otherwise subtract r (comparison is "
        "strict, so v exactly equal to D uses the small drain r). The drain is a plain subtraction: "
        "the volume may become negative and must not be clamped to zero. Let M be the maximum value "
        "of v immediately after any inflow addition (before draining), over all steps, and let "
        "v_final be the volume after the last step's drain. The output is v_final + (M - D) if "
        "M > D, otherwise v_final * 0.5. If n = 0, the output is 0.0. The clamping at C, the strict "
        "threshold at D, and the maximum over pre-drain values interact: a formula that ignores the "
        "order of add, clamp, and drain is wrong.",
        """
        def solve(words):
            capacity, threshold, large, small, n = (
                float(words[0]), float(words[1]), float(words[2]), float(words[3]), int(words[4]),
            )
            inflows = [float(w) for w in words[5:5 + n]]
            volume, peak = 0.0, 0.0
            for inflow in inflows:
                volume = min(volume + inflow, capacity)
                peak = max(peak, volume)
                volume = volume - large if volume > threshold else volume - small
            if n == 0:
                return 0.0
            return volume + (peak - threshold) if peak > threshold else volume * 0.5
        """,
        ("10 6 4 1 3 5 4 8", "10.0"),
        (("5 3 2 1 1 5", "5.0"), ("9 4 3 1 1 4", "1.5")),
        "12 5 3 2 4 6 6 1 9",
    ),
    _Problem(
        "radiometer-phase",
        "A directional radiometer averages angles using three or more weighted bearings rather than "
        "an arithmetic mean. Read n (3..500) pairs of angle a in degrees and positive weight w "
        "after the count. Let S be the sum of w*sin(a) and C the sum of w*cos(a), using degrees. "
        "Print the resultant strength sqrt(S*S+C*C) divided by total weight.",
        """
        from math import cos, hypot, radians, sin

        def solve(words):
            angles = map(radians, map(float, words[1::2]))
            weights = list(map(float, words[2::2]))
            resultant = sum(w * complex(cos(a), sin(a)) for a, w in zip(angles, weights))
            return hypot(resultant.real, resultant.imag) / sum(weights)
        """,
        ("4\n0 5\n90 5\n180 5\n270 5", "0.0"),
        (("3\n20 7\n380 1\n-340 12", "1.0"), ("3\n0 1\n90 2\n180 1", "0.5")),
        "3\n-45 2\n105 6\n380 2",
    ),
    _Problem(
        "dose-freeze-thaw",
        "A food sample is placed through a sequence of temperature holds. A hold lasts t minutes with "
        "temperature T. Its accumulated exposure is t*2^((T-reference)/10). Read n (0..1000) and "
        "the reference temperature, then n pairs t T. Durations are nonnegative and temperature "
        "differences are between -100 and 100. Print the total exposure in reference minutes.",
        """
        def solve(words):
            ref = float(words[1])
            values = list(map(float, words[2:]))
            return sum(t * 2 ** ((temp - ref) / 10) for t, temp in zip(values[::2], values[1::2]))
        """,
        ("3 20\n4 20\n3 30\n6 10", "13.0"),
        (("0 85", "0.0"), ("3 -10\n7 -30\n0 30\n4 -10", "5.75")),
        "2 31\n10 34\n17 29",
    ),
    _Problem(
        "film-thickness-interference",
        "An optical film experiment uses the phase-only model I = (1+cos(phi))/2 with "
        "phi = 4*pi*n*d/lambda. Read refractive index n and film thickness d, then m (1..500) "
        "followed by m pairs of wavelength lambda and positive response weight w. Lengths share one "
        "unit and each wavelength is positive. Print the weighted mean I across the bands.",
        """
        from math import cos, tau

        def solve(words):
            index, thickness = map(float, words[:2])
            wavelengths = map(float, words[3::2])
            weights = list(map(float, words[4::2]))
            intensity = sum(w * (1 + cos(2 * tau * index * thickness / lam)) / 2
                            for lam, w in zip(wavelengths, weights))
            return intensity / sum(weights)
        """,
        ("1 25 2\n100 3\n50 1", "0.25"),
        (("1.5 0 2\n250 9\n500 2", "1.0"), ("2 20 1\n160 1", "0.0")),
        "1.3 520 3\n420 5\n520 10\n750 3",
    ),
    _Problem(
        "permeameter-effective-flow",
        "Fluid flows through stacked layers in series with a common cross-sectional area. A layer of "
        "thickness L and positive permeability k has resistance L/k. Read n (1..500), then n pairs "
        "of positive thickness and permeability. Return the equivalent permeability of a uniform "
        "layer with the same total thickness and the same total resistance.",
        """
        def solve(words):
            thickness = list(map(float, words[1::2]))
            permeability = map(float, words[2::2])
            return sum(thickness) / sum(length / k for length, k in zip(thickness, permeability))
        """,
        ("2\n1 2\n3 6", "4.0"),
        (("1\n500 0.02", "0.02"), ("3\n1 10\n2 0.5\n9 10", "2.4")),
        "3\n0.2 0.001\n15 5\n0.8 0.02",
    ),
    _Problem(
        "lcg-window-max-threshold",
        "You are given integers n, s, a, c, m, w, t with n >= 0, 0 <= s < m, 0 <= a, c < m, m >= 2, and w >= 1. "
        "Define x_0 = s and x_i = (a * x_{i-1} + c) mod m for i = 1 .. n, and let v_i = x_i. Consider every "
        "contiguous window of exactly w consecutive values v_j .. v_{j+w-1} for j = 1 .. n-w+1; if n < w there "
        "are no windows. For each window let M be the maximum value in it. If M >= t, add M to an integer "
        "score; otherwise subtract (t - M) from the score. A maximum exactly equal to t counts as reaching "
        "the threshold. The score starts at 0. Print score / (n - w + 1) as a floating-point number when at "
        "least one window exists, and print 0.0 when n < w (including n = 0). Since n can be as large as "
        "200000 and w can be as large as n, you must compute all window maxima in O(n) total time, for "
        "example with a monotone deque; recomputing each window's maximum independently is quadratic and "
        "too slow. The input is one line of seven whitespace-separated integers: n s a c m w t.",
        """
        from collections import deque

        def solve(words):
            n, s, a, c, m, w, t = (int(x) for x in words[:7])
            if n < w:
                return 0.0
            window = deque()
            score = 0
            x = s
            for i in range(1, n + 1):
                x = (a * x + c) % m
                while window and window[0][0] <= i - w:
                    window.popleft()
                while window and window[-1][1] <= x:
                    window.pop()
                window.append((i, x))
                if i >= w:
                    best = window[0][1]
                    score += best if best >= t else best - t
            return score / (n - w + 1)
        """,
        ("6 1 5 3 16 2 10", "11.8"),
        (("3 1 5 3 16 5 10", "0.0"), ("200000 5 0 9 1000000007 100000 9", "9.0")),
        "120000 7 31 17 1000000003 50000 400",
    ),
    _Problem(
        "radioactive-two-stage-counter",
        "Two independent lab tracers start with masses a and b and have identical half-life h>0. "
        "Tracer A is counted immediately after an elapsed time t>=0, while tracer B is counted "
        "after another delay d>=0. Read a b h t d, with a and b nonnegative. Under ideal "
        "exponential decay print the sum of the masses at their separate counting times.",
        """
        def solve(words):
            a, b, half_life, time, delay = map(float, words)
            return a * 2 ** (-time / half_life) + b * 2 ** (-(time + delay) / half_life)
        """,
        ("8 4 3 3 3", "5.0"),
        (("0 8 4 0 8", "2.0"), ("2 3 8 0 0", "5.0")),
        "7 12 0.3 1.7 0.45",
    ),
    _Problem(
        "snowpack-layer-transit",
        "Pressure pulses traverse horizontal snowpack layers vertically. Each layer gives thickness "
        "h, wave speed v measured relative to the snow, and vertical bulk drift u, positive "
        "downwards. The first line is n (1..300), followed by n lines h v u with h>0 and v>|u|. "
        "A pulse goes down through the full stack and returns up the same path without reflection "
        "delay. Print the round-trip time.",
        """
        def solve(words):
            data = list(map(float, words[1:]))
            return sum(h / (v + u) + h / (v - u)
                       for h, v, u in zip(data[::3], data[1::3], data[2::3]))
        """,
        ("2\n4 2 0\n9 3 0", "10.0"),
        (("1\n8 3 -1", "6.0"), ("2\n2 3 2\n10 10 0", "4.4")),
        "2\n7.5 50 -17\n15 33 9",
    ),
    _Problem(
        "field-plot-water-fill",
        "Several open vessels stand on one level and share water at equal height y. Vessel i has "
        "constant cross-section A_i and depth H_i, so its water volume is A_i*min(y,H_i). "
        "Read n (1..500), target water volume V, and n positive pairs A_i H_i. V is between zero "
        "and total capacity inclusive. Print the smallest level y that produces V.",
        """
        def solve(words):
            remaining = float(words[1])
            vessels = sorted(zip(map(float, words[3::2]), map(float, words[2::2])))
            area = sum(a for _, a in vessels)
            level = 0.0
            for depth, surface in vessels:
                volume = area * (depth - level)
                if remaining <= volume:
                    return level + remaining / area
                remaining -= volume
                area -= surface
                level = depth
            return level
        """,
        ("2 9\n2 2\n1 10", "5.0"),
        (("1 0\n6 10", "0.0"), ("3 10\n3 2\n1 2\n1 8", "2.0")),
        "3 42\n3 3\n2 3\n12 5",
    ),
    _Problem(
        "imaging-signal-to-noise",
        "A telescope combines independent exposures by summation. Read n (1..1000), then n triples "
        "of expected source count s, expected background count b, and detector read-noise standard "
        "deviation r. All are nonnegative. Source and background have Poisson variance, so combined "
        "variance is the sum of s+b+r*r. Print combined expected source count divided by its "
        "combined standard deviation, with answer zero when variance is zero.",
        """
        from math import sqrt

        def solve(words):
            data = list(map(float, words[1:]))
            variance = sum(s + b + r ** 2 for s, b, r in zip(data[::3], data[1::3], data[2::3]))
            return sum(data[::3]) / sqrt(variance) if variance else 0.0
        """,
        ("2\n4 1 1\n8 2 0", "3.0"),
        (("1\n0 0 0", "0.0"), ("2\n3 0 2\n5 3 1", "2.0")),
        "3\n120 40 3\n311 100 4\n0 2 0.7",
    ),
    _Problem(
        "stratified-heat-mixing",
        "A batch process mixes liquid samples without heat loss or phase changes. The thermal "
        "capacity of a sample is its mass times its specific heat. Read n (1..500) then n "
        "triples of positive mass, positive specific heat and signed initial temperature. "
        "Print the common final temperature obtained by conserving total thermal energy.",
        """
        def solve(words):
            values = list(map(float, words[1:]))
            energy, capacity = 0.0, 0.0
            for mass, heat, temp in zip(values[::3], values[1::3], values[2::3]):
                weight = mass * heat
                capacity += weight
                energy += weight * temp
            return energy / capacity
        """,
        ("2\n3 2 10\n1 2 50", "20.0"),
        (("2\n1 1 -20\n2 0.5 10", "-5.0"), ("1\n3 1.5 78", "78.0")),
        "3\n11 0.4 -8\n0.7 4.2 0\n7 2.1 39",
    ),
    _Problem(
        "lcg-regime-reset-accumulator",
        "You are given integers n, s, a, c, m, t with n >= 0, 0 <= s < m, 0 <= a, c < m, and m >= 2. Define the "
        "derived sequence x_0 = s and x_i = (a * x_{i-1} + c) mod m for i = 1 .. n. Process the values v_i = "
        "x_i for i = 1 .. n in order, maintaining an integer accumulator A, initially 0, and a counter k, "
        "initially 0. For each value v: if v > t, add v to A; if v == t, set A to 0 and increment k (an "
        "exact hit on the threshold is a reset, not an addition); if v < t, subtract v from A, and if the "
        "result is negative, set A to 0 and increment k. After all n values, print A / (k + 1) as a "
        "floating-point number. When n = 0 no values are processed, so the result is 0 / 1 = 0.0. Because n "
        "may be as large as 200000, the pass must be a single linear scan; recomputing the accumulator from "
        "scratch after each step is quadratic and too slow. The input is one line of six whitespace-separated "
        "integers: n s a c m t.",
        """
        def solve(words):
            n, s, a, c, m, t = (int(w) for w in words[:6])
            accumulator, resets, value = 0, 0, s
            for _ in range(n):
                value = (a * value + c) % m
                if value > t:
                    accumulator += value
                elif value == t:
                    accumulator, resets = 0, resets + 1
                else:
                    accumulator -= value
                    if accumulator < 0:
                        accumulator, resets = 0, resets + 1
            return accumulator / (resets + 1)
        """,
        ("5 1 5 3 16 8", "14.0"),
        (("0 1 5 3 16 8", "0.0"), ("200000 12345 0 7 1000000007 3", "1400000.0")),
        "150000 42 65537 99991 1000000007 500000",
    ),

)


_SCIENTIFIC_VALID = (
    _Problem(
        "magnetometer-baseline-removal",
        "A magnetic observatory estimates background from samples at known times. The background is "
        "the straight line through the first and last measurement. Read n (2..500) and n pairs t b "
        "with strictly increasing t. Print the root mean square of residuals to that line, including "
        "both endpoint samples in the mean.",
        """
        from math import sqrt

        def solve(words):
            times = list(map(float, words[1::2]))
            field = list(map(float, words[2::2]))
            slope = (field[-1] - field[0]) / (times[-1] - times[0])
            squared = sum((b - field[0] - slope * (t - times[0])) ** 2 for t, b in zip(times, field))
            return sqrt(squared / len(times))
        """,
        ("4\n0 1\n1 5\n2 -1\n3 4", "2.5"),
        (("2\n-5 -6\n0 -8", "0.0"), ("4\n0 4\n1 9\n3 3\n4 4", "2.549509756796392")),
        "4\n-5 2.4\n-3 8\n7 -9\n27 -2.1",
    ),
    _Problem(
        "canopy-shadow-extent",
        "Survey plots are laid out on a straight line. Each tree adds a shadow over a real interval "
        "from base coordinate x to x+h*c, where h is its nonnegative height and c is a shared signed "
        "factor for the sun direction. Read n (0..500), c and n pairs x h. Print the length of ground "
        "covered by at least one shadow on the whole line.",
        """
        def solve(words):
            factor = float(words[1])
            intervals = []
            for x, height in zip(map(float, words[2::2]), map(float, words[3::2])):
                end = x + height * factor
                intervals.append((min(x, end), max(x, end)))
            total = 0.0
            right = float("-inf")
            for start, end in sorted(intervals):
                total += max(0.0, end - max(start, right))
                right = max(right, end)
            return total
        """,
        ("2 1\n2 4\n5 4", "7.0"),
        (("0 -3", "0.0"), ("3 -2\n4 2\n5 1\n9 1", "7.0")),
        "4 1.5\n-8 2.4\n0 3\n1 1\n7 0",
    ),
    _Problem(
        "oxygen-interval-minimum",
        "An aquarium probe follows a quadratic oxygen model over a closed observation window. "
        "Read six real numbers a b c L R scale, with L<=R and scale>0. Concentration at time t is "
        "scale*(a*t*t+b*t+c). Print its minimum over the whole window, even if the minimum occurs "
        "between observed endpoints. The coefficients can have either sign.",
        """
        def solve(words):
            a, b, c, left, right, scale = map(float, words)
            points = [left, right]
            if a > 0:
                vertex = -b / (2 * a)
                if left <= vertex <= right:
                    points.append(vertex)
            return scale * min((a * t + b) * t + c for t in points)
        """,
        ("1 -4 7 0 4 2", "6.0"),
        (("-2 0 0 -1 2 1", "-8.0"), ("0 5 -3 1 1 0.5", "1.0")),
        "2 3 17 -0.5 8 0.2",
    ),
    _Problem(
        "distillation-tray-balance",
        "A screening model of a tray stack says the exiting mixture splits into two positive streams. "
        "Read inlet flow F and its solute fraction x, then the two outlet fractions a and b with "
        "0<=a<x<b<=1. Solve the total-flow and solute-flow balances. Print the mass flow in the "
        "outlet whose solute fraction is b. All inputs are real, and F is positive.",
        """
        def solve(words):
            flow, inlet, low, high = map(float, words)
            return flow * ((inlet - low) / (high - low))
        """,
        ("300 0.35 0.2 0.7", "90.0"),
        (("10 0.01 0 1", "0.1"), ("7 0.8 0.6 1", "3.5")),
        "920 0.57 0.31 0.91",
    ),
    _Problem(
        "lunar-wheel-distance",
        "A rover moves in a plane. Read n (0..500), its initial heading in degrees from the positive "
        "horizontal axis, then n pairs turn angle and nonnegative travel distance. For each pair "
        "first add the signed turn to the heading, then travel that distance in the updated direction. "
        "Print the straight-line distance from the starting point.",
        """
        from math import cos, hypot, radians, sin

        def solve(words):
            heading = float(words[1])
            x, y = 0.0, 0.0
            for turn, distance in zip(map(float, words[2::2]), map(float, words[3::2])):
                heading = (heading + turn) % 360
                theta = radians(heading)
                x += distance * cos(theta)
                y += distance * sin(theta)
            return hypot(x, y)
        """,
        ("2 0\n0 3\n90 4", "5.0"),
        (("0 37", "0.0"), ("4 -50\n0 3\n90 3\n90 3\n90 3", "0.0"), ("2 13\n90 6\n180 2", "4.0")),
        "3 19\n90 1.2\n-739 6.3\n41 9.4",
    ),
    _Problem(
        "spectrometer-rank-match",
        "A spectrometer calibrates by matching each unlabelled peak to a distinct catalog wavelength. "
        "There are equally many peaks and catalog lines, and crossings are forbidden: a peak with "
        "smaller measured wavelength must match a smaller catalog wavelength. Read n (1..500), n "
        "distinct real measured wavelengths and n distinct real catalog wavelengths, each list "
        "in arbitrary order. Print the largest absolute wavelength error among the forced matches.",
        """
        def solve(words):
            count = int(words[0])
            peaks = sorted(map(float, words[1:1 + count]))
            known = sorted(map(float, words[1 + count:]))
            return max(abs(peak - line) for peak, line in zip(peaks, known))
        """,
        ("3\n7 1 4\n9 3 0", "2.0"),
        (("1\n4.125\n4.125", "0.0"), ("3\n8 2 1\n0.5 8.1 2.33", "0.5")),
        "4\n413.4 399 520.01 550\n520 413.6 412 541",
    ),
)


_CONTEST_TRAIN = (
    _Problem(
        "no-echo-triples",
        "A string s of length n over the alphabet {0,1,2} is echo-free if it never happens that "
        "s[i] = s[i+2] for any index i with 0 <= i <= n-3: no three consecutive characters may have "
        "equal first and last characters, so substrings like 010, 121, 202 are forbidden, while 012, "
        "001, 112 are fine. Adjacent equal characters are allowed. Count the echo-free strings of "
        "length n. The input is a single integer n with 0 <= n <= 2000, and the empty string counts "
        "as one echo-free string. Print the count modulo 998244353.",
        """
        def solve(words):
            n = int(words[0])
            if n == 0:
                return 1
            if n == 1:
                return 3
            dp = {(a, b): 1 for a in range(3) for b in range(3)}
            for _ in range(2, n):
                table = {}
                for (a, b), count in dp.items():
                    for c in range(3):
                        if c != a:
                            key = (b, c)
                            table[key] = (table.get(key, 0) + count) % 998244353
                dp = table
            return sum(dp.values()) % 998244353
        """,
        ("3", "18"),
        (("0", "1"), ("4", "36")),
        "7",
    ),
    _Problem(
        "tram-transfer-points",
        "A tram operator gives a directed list of permitted one-minute connections between stops. "
        "Some stops are closed and attempting to enter one is forbidden. Read n m s t k, then k distinct "
        "closed stop numbers followed by m pairs u v of allowed directed connections. Stops are numbered "
        "1 through n and neither s nor t is closed. With n,m<=200000, print the minimum number of "
        "connections from s to t, or -1 if t is unreachable.",
        """
        from collections import deque

        def solve(words):
            n, m, start, goal, k, *data = map(int, words)
            closed = set(data[:k])
            graph = [[] for _ in range(n + 1)]
            for u, v in zip(data[k::2], data[k + 1::2]):
                graph[u].append(v)
            queue = deque([(start, 0)])
            visited = closed | {start}
            while queue:
                stop, distance = queue.popleft()
                if stop == goal:
                    return distance
                for neighbor in graph[stop]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, distance + 1))
            return -1
        """,
        ("5 5 1 5 1\n2\n1 2\n2 5\n1 3\n3 4\n4 5", "3"),
        (("3 2 1 3 0\n3 2\n2 1", "-1"), ("1 0 1 1 0", "0")),
        "5 4 4 2 1\n1\n4 3\n3 2\n4 5\n5 2",
    ),
    _Problem(
        "parade-rotation-score",
        "Cyclically rotate a row of parade flags to maximize its score. A rotation with flags a[0] "
        "through a[n-1] in left to right order scores the sum of (i+1)*a[i]. Read n (1..200000) and "
        "n signed integer flag values. Print the largest score over all n rotations, including "
        "the original order.",
        """
        def solve(words):
            n, *flags = map(int, words)
            total = sum(flags)
            score = sum(i * a for i, a in enumerate(flags, 1))
            best = score
            for first in flags[:-1]:
                score += n * first - total
                best = max(best, score)
            return best
        """,
        ("3\n3 1 2", "14"),
        (("1\n-7", "-7"), ("4\n-2 -2 -2 -2", "-20")),
        "5\n-50 2 3 -4 5",
    ),
    _Problem(
        "touching-segments",
        "You are given n closed segments on a line, the i-th being [l_i, r_i] with l_i <= r_i. A "
        "set of segments is compatible if any two segments in it intersect in at most one point: "
        "they may touch at a shared endpoint but must not overlap over an interval of positive "
        "length. Point segments with l_i = r_i are allowed and overlap nothing. Find the maximum "
        "size of a compatible subset. The first token is an integer n (0 <= n <= 2000), then 2n "
        "integers l_1 r_1 l_2 r_2 ... l_n r_n with -10^9 <= l_i <= r_i <= 10^9. For n = 0 the "
        "answer is 0. Print the maximum number of pairwise compatible segments. A plain sweep that "
        "treats point segments like intervals gives wrong answers; reason about which pairs "
        "actually conflict.",
        """
        def solve(words):
            n = int(words[0])
            values = [int(w) for w in words[1:1 + 2 * n]]
            segments = list(zip(values[0::2], values[1::2]))
            points = [l for l, r in segments if l == r]
            spans = sorted(((l, r) for l, r in segments if l < r), key=lambda span: (span[1], span[0]))
            count, last = len(points), None
            for l, r in spans:
                if last is None or l >= last:
                    count += 1
                    last = r
            return count
        """,
        ("4\n1 3\n2 5\n3 4\n5 7", "3"),
        (("0", "0"), ("3\n2 2\n2 2\n2 2", "3")),
        "5\n-5 -1\n-1 0\n0 4\n4 4\n10 20",
    ),
    _Problem(
        "archive-bundle-pairs",
        "An archive may bundle any two distinct folders whose sizes sum to at most capacity C. A "
        "folder may be used in one bundle at most. Read n C and the n positive integer folder sizes. "
        "Folders larger than C can remain unpaired. Print the maximum number of disjoint bundles. "
        "The number of folders is between 1 and 200000.",
        """
        def solve(words):
            _, capacity, *sizes = map(int, words)
            sizes.sort()
            left, right, bundles = 0, len(sizes) - 1, 0
            while left < right:
                if sizes[left] + sizes[right] <= capacity:
                    left += 1
                    bundles += 1
                right -= 1
            return bundles
        """,
        ("5 9\n2 3 5 6 12", "2"),
        (("4 5\n3 3 3 3", "0"), ("5 4\n2 2 2 2 2", "2"), ("1 100\n1", "0")),
        "6 11\n1 2 3 8 9 10",
    ),
    _Problem(
        "market-stamp-change",
        "A market issues stamps of arbitrary denominations. You can use any denomination any number "
        "of times. Given n denominations and target total R, print the fewest stamps needed to make "
        "exactly R, or -1 if impossible. Read n R and n positive integer denominations, with "
        "1<=n<=30 and 0<=R<=10000. Denominations may repeat.",
        """
        def solve(words):
            _, target, *coins = map(int, words)
            best = [0] + [target + 1] * target
            for total in range(1, target + 1):
                for coin in coins:
                    if coin <= total:
                        best[total] = min(best[total], best[total - coin] + 1)
            return best[target] if best[target] <= target else -1
        """,
        ("3 6\n1 3 4", "2"),
        (("2 7\n4 6", "-1"), ("3 0\n1 1 8", "0")),
        "4 31\n3 7 9 12",
    ),
    _Problem(
        "cairn-rise-window",
        "A ridge walk has n reading points. Read n, a nonnegative relief limit D, and n signed "
        "integer altitudes in path order. Find the longest contiguous stretch in which the "
        "highest reading minus the lowest reading is at most D. Print its length. The walk "
        "contains 1 through 200000 points.",
        """
        from collections import deque

        def solve(words):
            _, limit, *height = map(int, words)
            maximum, minimum = deque(), deque()
            left, best = 0, 0
            for right, current in enumerate(height):
                while maximum and height[maximum[-1]] < current:
                    maximum.pop()
                while minimum and height[minimum[-1]] > current:
                    minimum.pop()
                maximum.append(right)
                minimum.append(right)
                while height[maximum[0]] - height[minimum[0]] > limit:
                    if maximum[0] == left:
                        maximum.popleft()
                    if minimum[0] == left:
                        minimum.popleft()
                    left += 1
                best = max(best, right - left + 1)
            return best
        """,
        ("5 3\n5 6 7 10 8", "3"),
        (("4 0\n-3 -3 -3 8", "3"), ("4 20\n-1 3 4 3", "4")),
        "9 11\n-9 2 1 10 9 5 -2 0 -11",
    ),
    _Problem(
        "school-ribbon-switch",
        "A row of n ribbons each shows either R or B. A move flips one ribbon's color. Choose a "
        "cut anywhere, including either end. The desired row has only R to the left of the cut "
        "and only B to its right. Read n (1..200000) and the current row. Print the minimum "
        "number of flips over every cut.",
        """
        def solve(words):
            text = words[1]
            changes = text.count("R")
            best = changes
            for color in text:
                changes += 1 if color == "B" else -1
                best = min(best, changes)
            return best
        """,
        ("5\nBRBRB", "2"),
        (("4\nRRRR", "0"), ("5\nBBRRR", "2"), ("4\nBRRB", "1")),
        "7\nBBRBRRR",
    ),
    _Problem(
        "parcel-label-collisions",
        "A courier writes integer labels on a line of n parcels. A pair collides when its labels "
        "differ by exactly D in absolute value. Read n D followed by n labels, with "
        "1<=n<=200000 and D>=0. Labels can be negative and duplicates are allowed. Print the "
        "number of unordered pairs of distinct parcel positions that collide.",
        """
        from collections import Counter

        def solve(words):
            _, gap, *labels = map(int, words)
            counts = Counter(labels)
            if gap == 0:
                return sum(total * (total - 1) // 2 for total in counts.values())
            return sum(total * counts.get(label + gap, 0) for label, total in counts.items())
        """,
        ("6 2\n1 1 -1 3 3 9", "6"),
        (("5 0\n2 2 2 -1 -1", "4"), ("1 0\n2", "0")),
        "6 4\n-10 -6 -6 -2 2 10",
    ),
    _Problem(
        "festival-badge-groups",
        "Visitors enter a festival with integer badge identifiers. Find the number of contiguous "
        "segments of the arrival order whose badge sum is divisible by positive M; count each "
        "segment by its start and end positions and exclude empty segments. Read n M followed "
        "by n signed integers, with 1<=n<=200000 and 1<=M<=1000000000. Print the exact count.",
        """
        from collections import Counter

        def solve(words):
            _, modulus, *badges = map(int, words)
            seen = Counter({0: 1})
            prefix = result = 0
            for badge in badges:
                prefix = (prefix + badge) % modulus
                result += seen[prefix]
                seen[prefix] += 1
            return result
        """,
        ("5 3\n3 1 -1 2 1", "6"),
        (("4 1\n-1 2 0 3", "10"), ("3 13\n1 2 1", "0")),
        "8 9\n-4 6 3 -1 -4 4 7 2",
    ),
    _Problem(
        "museum-key-route",
        "A museum floor is a rectangular character grid. S marks the start, G the goal, # a wall, "
        ". open floor, a a tile that gives a reusable key, and A a door that requires previously "
        "taking the key. Movement is orthogonal and has unit cost. Read H W (both at most 200) "
        "and H grid rows with one S and one G. Print the shortest valid route length or -1 if "
        "there is no such route.",
        """
        from collections import deque

        def solve(words):
            height, width = map(int, words[:2])
            grid = words[2:]
            start = next((r, line.index("S")) for r, line in enumerate(grid) if "S" in line)
            queue = deque([(*start, False, 0)])
            visited = {(*start, False)}
            while queue:
                row, col, key, moves = queue.popleft()
                if grid[row][col] == "G":
                    return moves
                for nr, nc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                    if not (0 <= nr < height and 0 <= nc < width):
                        continue
                    tile = grid[nr][nc]
                    if tile == "#" or (tile == "A" and not key):
                        continue
                    state = (nr, nc, key or tile == "a")
                    if state not in visited:
                        visited.add(state)
                        queue.append((*state, moves + 1))
            return -1
        """,
        ("2 4\nS.AG\n.a##", "5"),
        (("1 3\nSAG", "-1"), ("1 2\nSG", "1")),
        "3 5\nG.A.S\n##.##\n...a.",
    ),
    _Problem(
        "theater-row-inversions",
        "Theater patrons queue with n distinct ticket numbers. An inversion is a pair of positions "
        "i<j whose ticket numbers satisfy t[i]>t[j]. Input is n (1..200000) then the ticket "
        "numbers, which may be any signed 64-bit integers. Print the number of inversions in "
        "the original queue.",
        """
        def solve(words):
            n, *tickets = map(int, words)
            rank = {value: i for i, value in enumerate(sorted(tickets), 1)}
            tree = [0] * (n + 1)
            inversions = 0
            for value in reversed(tickets):
                index = rank[value] - 1
                while index:
                    inversions += tree[index]
                    index -= index & -index
                index = rank[value]
                while index <= n:
                    tree[index] += 1
                    index += index & -index
            return inversions
        """,
        ("5\n9 3 7 1 6", "7"),
        (("4\n3 2 1 0", "6"), ("4\n-8 -7 0 90", "0")),
        "6\n22 -90 100 8 -1 76",
    ),
)


_CONTEST_VALID = (
    _Problem(
        "clockmakers-common-chime",
        "Three clocks are scheduled to chime periodically. For each clock read a positive integer "
        "period p and a phase r in [0,p). At integer time t that clock chimes exactly when t mod p "
        "equals r. The fourth line contains a nonnegative lower bound L. Print the smallest t>=L "
        "when all three chime, or -1 if no common time exists. The periods and L are at most 10^9.",
        """
        from math import gcd

        def solve(words):
            *clocks, limit = map(int, words)
            residue, period = 0, 1
            for next_period, phase in zip(clocks[::2], clocks[1::2]):
                shared = gcd(period, next_period)
                difference = phase - residue
                if difference % shared:
                    return -1
                reduced = next_period // shared
                count = (difference // shared) * pow(period // shared, -1, reduced) % reduced
                residue += period * count
                period *= reduced
            return residue + max(0, (limit - residue + period - 1) // period) * period
        """,
        ("2 1\n3 2\n5 3\n25", "53"),
        (("4 1\n6 0\n1 0\n0", "-1"), ("12 5\n6 5\n4 1\n17", "17")),
        "1000000000 1\n999999999 2\n17 3\n1000000",
    ),
    _Problem(
        "pottery-kiln-work-order",
        "A pottery kiln can handle one firing at a time. Job i occupies the half-open interval "
        "[s_i,e_i) and is worth p_i points. Gaps between chosen jobs may be idle, and one firing "
        "can start when another ends. Read n (1..200000) and n integer triples s e p, with "
        "s<e and signed p. Print the maximum total points, allowing the empty schedule.",
        """
        from bisect import bisect_right

        def solve(words):
            data = list(map(int, words[1:]))
            jobs = sorted(zip(data[1::3], data[::3], data[2::3]))
            ends = [end for end, _, _ in jobs]
            points = [0]
            for i, (_, start, reward) in enumerate(jobs):
                previous = bisect_right(ends, start, 0, i)
                points.append(max(points[-1], points[previous] + reward))
            return points[-1]
        """,
        ("4\n0 2 4\n2 4 4\n0 4 7\n3 9 5", "9"),
        (("2\n1 2 -4\n2 5 -2", "0"), ("3\n-3 0 8\n0 2 9\n-3 1 10", "17")),
        "5\n2 6 10\n1 3 7\n5 7 12\n3 5 8\n0 8 20",
    ),
    _Problem(
        "apple-crates-equal-share",
        "Crates with positive integer fruit counts are queued in order. Choose exactly k nonempty "
        "contiguous groups that partition the queue. For a group its load is its total fruit "
        "count. Print the smallest possible value of the largest load. Input is n k followed "
        "by n counts, with 1<=k<=n<=200000 and counts at most 10^9.",
        """
        def solve(words):
            _, groups, *fruit = map(int, words)
            low, high = max(fruit), sum(fruit)
            while low < high:
                cutoff = (low + high) // 2
                parts, load = 1, 0
                for count in fruit:
                    load += count
                    if load > cutoff:
                        parts += 1
                        load = count
                if parts <= groups:
                    high = cutoff
                else:
                    low = cutoff + 1
            return low
        """,
        ("5 2\n7 2 5 10 8", "18"),
        (("3 1\n2 900000000 900000000", "1800000002"), ("3 3\n7 1 1", "7")),
        "7 3\n2 7 2 4 9 5 2",
    ),
    _Problem(
        "harbor-pier-blackouts",
        "The harbor has an ordered sequence of maintenance events. CLOSE x closes pier x and OPEN x "
        "reopens it. For each ASK x print on its own line the smallest available pier number at least x, "
        "or -1 if there is no such pier. Read n q, then n distinct positive "
        "pier numbers, then q command-number pairs. All piers start open; updates name existing "
        "piers and repeat updates have no additional effect. Both n and q are between 1 and 200000.",
        """
        from bisect import bisect_left

        def solve(words):
            n, q = map(int, words[:2])
            piers = sorted(map(int, words[2:2 + n]))
            size = 1 << (n - 1).bit_length()
            missing = float("inf")
            tree = [missing] * (2 * size)
            tree[size:size + n] = piers
            for index in range(size - 1, 0, -1):
                tree[index] = min(tree[2 * index], tree[2 * index + 1])
            answers = []
            for action, number in zip(words[2 + n::2], words[3 + n::2]):
                value = int(number)
                index = size + bisect_left(piers, value)
                if action == "ASK":
                    best, stop = missing, 2 * size
                    while index < stop:
                        if index % 2:
                            best = min(best, tree[index])
                            index += 1
                        index //= 2
                        stop //= 2
                    answers.append(str(best if best != missing else -1))
                else:
                    tree[index] = value if action == "OPEN" else missing
                    index //= 2
                    while index:
                        tree[index] = min(tree[2 * index], tree[2 * index + 1])
                        index //= 2
            return "\\n".join(answers)
        """,
        ("3 5\n20 12 45\nASK 13\nCLOSE 20\nASK 13\nOPEN 20\nASK 20", "20\n45\n20"),
        (("1 3\n3\nCLOSE 3\nCLOSE 3\nASK 1", "-1"), ("2 2\n10 80\nASK 81\nASK 1", "-1\n10")),
        "5 5\n2 9 99 7 100\nCLOSE 9\nASK 8\nCLOSE 99\nASK 9\nASK 2",
    ),
    _Problem(
        "orchard-irrigation-plan",
        "An orchard has an undirected pipe plan between numbered plots. All plots must be connected "
        "to each other by selected pipes. Read n m then m rows u v w for the endpoints and nonnegative "
        "cost of each candidate pipe. Parallel pipes are allowed. Plots have numbers 1..n and "
        "1<=n<=200000, 0<=m<=200000. Print the minimum cost or -1 when connection is impossible.",
        """
        def solve(words):
            n, m, *data = map(int, words)
            parent = list(range(n + 1))
            size = [1] * (n + 1)

            def root(node):
                while node != parent[node]:
                    parent[node] = parent[parent[node]]
                    node = parent[node]
                return node

            cost = 0
            for price, left, right in sorted(zip(data[2::3], data[::3], data[1::3])):
                a, b = root(left), root(right)
                if a == b:
                    continue
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
                n -= 1
                cost += price
            return cost if n == 1 else -1
        """,
        ("4 5\n1 2 3\n2 3 4\n1 3 2\n3 4 1\n1 4 8", "6"),
        (("3 2\n1 2 0\n1 2 2", "-1"), ("1 0", "0")),
        "3 4\n1 2 8\n1 2 2\n2 3 5\n1 3 1",
    ),
    _Problem(
        "council-dependency-slots",
        "A council assigns one distinct time slot to each numbered agenda item. Every constraint "
        "u v means item u must occur before item v. Read n m and m constraints, with items "
        "numbered 1..n, 1<=n<=200000 and 0<=m<=200000. Print the lexicographically smallest valid ordering "
        "as one space-separated line, or print IMPOSSIBLE if none exists. Constraints may repeat.",
        """
        from heapq import heapify, heappop, heappush

        def solve(words):
            n, m, *edges = map(int, words)
            incoming = [0] * (n + 1)
            graph = [[] for _ in range(n + 1)]
            for first, after in zip(edges[::2], edges[1::2]):
                graph[first].append(after)
                incoming[after] += 1
            ready = [item for item in range(1, n + 1) if incoming[item] == 0]
            heapify(ready)
            order = []
            while ready:
                item = heappop(ready)
                order.append(item)
                for after in graph[item]:
                    incoming[after] -= 1
                    if incoming[after] == 0:
                        heappush(ready, after)
            return " ".join(map(str, order)) if len(order) == n else "IMPOSSIBLE"
        """,
        ("5 3\n5 1\n4 1\n2 3", "2 3 4 5 1"),
        (("3 3\n1 2\n2 1\n2 3", "IMPOSSIBLE"), ("3 3\n3 1\n3 1\n1 2", "3 1 2")),
        "6 5\n6 3\n2 1\n6 4\n4 2\n2 5",
    ),
)


def authored_programming():
    """Yield original standard-I/O tasks with their model-facing and grader records."""
    for family, split, problems in (
        ("scientific", "train", _SCIENTIFIC_TRAIN),
        ("scientific", "valid", _SCIENTIFIC_VALID),
        ("contest", "train", _CONTEST_TRAIN),
        ("contest", "valid", _CONTEST_VALID),
    ):
        for problem in problems:
            yield problem.record(family, split)
