"""Numbers plotted in r07 (RLPD) figures (FG 7.1.2 dilution; FG 7.2.3 min of M critics)."""
import math
D = 1913
def dilution_report():
  for n in (0, 1913, 10000, 50000, 55824):
    print("N_on %6d  demo share %.3f  demo frames per 256: %.1f" % (n, D / (D + n), 256 * D / (D + n)))
# expected minimum of M iid standard normals, by numerical integration
def emin(M, lo=-8.0, hi=8.0, n=160000):
    h = (hi - lo) / n; s = 0.0
    for i in range(n + 1):
        x = lo + i * h
        phi = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
        Phi = 0.5 * (1 + math.erf(x / math.sqrt(2)))
        f = x * M * phi * (1 - Phi) ** (M - 1)
        s += f * (0.5 if i in (0, n) else 1.0)
    return s * h
if __name__ == "__main__":
    dilution_report()
    for M in range(1, 11):
        print("M=%2d  E[min] = %.3f sigma_err" % (M, emin(M)))
