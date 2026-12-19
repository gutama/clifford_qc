# Shots to target by instance

The entries give the first total simulated shots reaching the indicated absolute error. Each pair is **median / 90th percentile** over 32 seeds. A dash means the arm missed the target at every budget through 1e15. The last three rows repeat the cluster calculation after RHF convergence. See the [protocol](../../docs/community.md).

SCI uses zero shots. The three error columns give the signed, noiseless errors in mHa at the same nominal basis size M. Bond lengths are in Å.

| System | M | SCI | A-CASE | GCIM | A-CASE 1.6 | A-CASE 0.16 | GCIM 1.6 | GCIM 0.16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N2-0.800 | 16 | ≈0 | ≈0 | 0.2681 | 1e10 / 1e11 | 1e12 / 1e13 | 1e12 / — | — / — |
| N2-1.000 | 16 | ≈0 | ≈0 | 38.8037 | 1e10 / 1e11 | 1e12 / 1e13 | — / — | — / — |
| N2-1.200 | 16 | ≈0 | ≈0 | 4.1659 | 1e10 / 1e10 | 1e12 / 1e12 | — / — | — / — |
| N2-1.400 | 16 | ≈0 | ≈0 | ≈0 | 1e10 / 1e10 | 1e11 / 1e12 | — / — | — / — |
| N2-1.600 | 16 | ≈0 | ≈0 | 25.5147 | 1e10 / 1e11 | 1e11 / 1e13 | — / — | — / — |
| N2-1.800 | 16 | ≈0 | ≈0 | ≈0 | 1e10 / 1e11 | 1e12 / 1e13 | 1e12 / — | — / — |
| N2-2.000 | 16 | ≈0 | ≈0 | ≈0 | 1e10 / 1e11 | 1e12 / 1e13 | 1e12 / — | 1e14 / — |
| N2-2.200 | 16 | ≈0 | ≈0 | 0.0403 | 1e10 / 1e11 | 1e12 / 1e13 | 1e12 / — | 1e14 / — |
| N2-2.400 | 16 | ≈0 | ≈0 | ≈0 | 1e10 / 1e11 | 1e12 / 1e13 | 1e12 / — | 1e14 / — |
| N2-2.600 | 16 | ≈0 | ≈0 | 0.0003 | 1e10 / 1e11 | 1e12 / 1e13 | 1e13 / — | 1e15 / — |
| N2-2.800 | 16 | ≈0 | ≈0 | 0.0023 | 1e10 / 1e11 | 1e12 / 1e13 | 1e13 / — | 1e15 / — |
| FeS-1.826 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e11 / 1e12 | 1e13 / 1e15 |
| FeS-2.000 | 32 | ≈0 | ≈0 | 0.0036 | 1e11 / 1e12 | 1e14 / 1e14 | 1e12 / 1e12 | 1e14 / 1e14 |
| FeS-2.200 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e13 | 1e14 / 1e15 |
| FeS-2.400 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e11 / 1e13 | 1e14 / 1e14 |
| FeS-2.600 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e13 | 1e14 / 1e14 |
| FeS-2.800 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e13 | 1e14 / — |
| FeS-3.000 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e11 / 1e13 | 1e14 / 1e15 |
| FeS-3.200 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e13 | 1e14 / 1e14 |
| FeS-3.600 | 32 | ≈0 | ≈0 | 1.6236 | 1e11 / 1e12 | 1e13 / 1e14 | 1e13 / — | — / — |
| FeS-3.700 | 32 | ≈0 | ≈0 | 1.2293 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e14 | — / — |
| FeS-4.000 | 32 | ≈0 | ≈0 | ≈0 | 1e11 / 1e12 | 1e13 / 1e14 | 1e11 / 1e12 | 1e13 / 1e15 |
| FeS-4.200 | 32 | ≈0 | ≈0 | 0.0001 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e13 | 1e15 / 1e15 |
| FeS-4.500 | 32 | ≈0 | ≈0 | 0.2550 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e14 | — / — |
| FeS-4.800 | 32 | ≈0 | ≈0 | 0.0237 | 1e11 / 1e12 | 1e13 / 1e14 | 1e12 / 1e14 | 1e14 / — |
| U2-2.000 | 120 | 0.2098 | 0.2098 | 83.3684 | 1e13 / 1e15 | — / — | — / — | — / — |
| U2-2.200 | 120 | 0.0797 | 0.0797 | 14.4694 | 1e12 / 1e13 | 1e14 / 1e15 | — / — | — / — |
| U2-2.400 | 120 | 0.1042 | 0.1042 | 12.5439 | 1e12 / 1e12 | 1e14 / 1e15 | — / — | — / — |
| U2-2.480 | 120 | 0.1030 | 0.1030 | 16.1035 | 1e12 / 1e13 | 1e14 / 1e15 | — / — | — / — |
| U2-2.600 | 120 | 0.1243 | 0.1243 | 11.7420 | 1e12 / 1e13 | 1e14 / — | — / — | — / — |
| U2-2.800 | 120 | 0.1906 | 0.1906 | 17.1165 | 1e12 / 1e13 | — / — | — / — | — / — |
| Fe2S2-4e4o-cycle50 | 16 | 0.0001 | 0.0001 | 0.0404 | 1e9 / 1e10 | 1e11 / 1e12 | 1e9 / 1e10 | 1e11 / 1e12 |
| Fe2S2-6e6o-cycle50 | 120 | ≈0 | ≈0 | 0.2964 | 1e12 / 1e12 | 1e14 / 1e15 | 1e12 / 1e15 | 1e13 / — |
| Fe2S2-8e6o-cycle50 | 80 | 0.0001 | 0.0001 | 0.2460 | 1e12 / 1e12 | 1e13 / 1e14 | 1e12 / 1e14 | — / — |
| Fe2S2-4e4o-newton | 16 | 0.0001 | 0.0001 | 0.0326 | 1e9 / 1e10 | 1e11 / 1e12 | 1e8 / 1e10 | 1e11 / 1e12 |
| Fe2S2-6e6o-newton | 120 | ≈0 | ≈0 | 0.2668 | 1e12 / 1e13 | 1e14 / 1e14 | 1e12 / 1e14 | — / — |
| Fe2S2-8e6o-newton | 80 | 0.0001 | 0.0001 | 0.2229 | 1e11 / 1e12 | 1e13 / 1e14 | 1e11 / 1e14 | — / — |

## Classical selected CI under determinant caps

The first two columns give the smallest determinant support on the complete Epstein–Nesbet path meeting each target. Each remaining pair gives a noiseless arm’s determinant count and the signed error (mHa) of classical SCI with at most that many determinants. The classical arm takes zero shots. Its CSF count can differ from M when matching determinant support.

| System | SCI 1.6 | SCI 0.16 | A-CASE cap / SCI error | GCIM cap / SCI error |
|---|---:|---:|---:|---:|
| N2-0.800 | 9 | 16 | 28 / ≈0 | 20 / ≈0 |
| N2-1.000 | 20 | 20 | 28 / ≈0 | 10 / 31.4540 |
| N2-1.200 | 10 | 12 | 28 / ≈0 | 26 / ≈0 |
| N2-1.400 | 10 | 12 | 28 / ≈0 | 20 / ≈0 |
| N2-1.600 | 10 | 12 | 28 / ≈0 | 18 / ≈0 |
| N2-1.800 | 10 | 11 | 28 / ≈0 | 20 / ≈0 |
| N2-2.000 | 10 | 10 | 28 / ≈0 | 20 / ≈0 |
| N2-2.200 | 10 | 10 | 28 / ≈0 | 20 / ≈0 |
| N2-2.400 | 10 | 10 | 28 / ≈0 | 18 / ≈0 |
| N2-2.600 | 10 | 10 | 28 / ≈0 | 18 / ≈0 |
| N2-2.800 | 10 | 10 | 28 / ≈0 | 18 / ≈0 |
| FeS-1.826 | 9 | 11 | 33 / ≈0 | 18 / ≈0 |
| FeS-2.000 | 8 | 10 | 33 / ≈0 | 19 / 0.0004 |
| FeS-2.200 | 8 | 8 | 33 / ≈0 | 18 / ≈0 |
| FeS-2.400 | 8 | 8 | 33 / ≈0 | 18 / ≈0 |
| FeS-2.600 | 8 | 8 | 33 / ≈0 | 17 / ≈0 |
| FeS-2.800 | 8 | 8 | 33 / ≈0 | 18 / ≈0 |
| FeS-3.000 | 8 | 10 | 33 / ≈0 | 17 / ≈0 |
| FeS-3.200 | 10 | 10 | 33 / ≈0 | 17 / ≈0 |
| FeS-3.600 | 10 | 10 | 33 / ≈0 | 17 / 0.0007 |
| FeS-3.700 | 9 | 10 | 33 / ≈0 | 17 / ≈0 |
| FeS-4.000 | 8 | 8 | 33 / ≈0 | 18 / ≈0 |
| FeS-4.200 | 9 | 12 | 33 / ≈0 | 18 / ≈0 |
| FeS-4.500 | 11 | 15 | 33 / ≈0 | 19 / 0.0152 |
| FeS-4.800 | 8 | 11 | 33 / ≈0 | 18 / 0.0162 |
| U2-2.000 | 223 | 309 | 301 / 0.2098 | 400 / ≈0 |
| U2-2.200 | 200 | 282 | 297 / 0.0797 | 400 / ≈0 |
| U2-2.400 | 201 | 294 | 302 / 0.0975 | 398 / ≈0 |
| U2-2.480 | 204 | 290 | 302 / 0.1030 | 399 / ≈0 |
| U2-2.600 | 218 | 292 | 298 / 0.1243 | 400 / ≈0 |
| U2-2.800 | 217 | 301 | 295 / 0.1906 | 400 / ≈0 |
| Fe2S2-4e4o-cycle50 | 2 | 4 | 28 / 0.0001 | 17 / 0.0040 |
| Fe2S2-6e6o-cycle50 | 3 | 27 | 268 / ≈0 | 208 / 0.0002 |
| Fe2S2-8e6o-cycle50 | 5 | 19 | 179 / 0.0001 | 117 / 0.0015 |
| Fe2S2-4e4o-newton | 2 | 4 | 28 / 0.0001 | 17 / 0.0034 |
| Fe2S2-6e6o-newton | 3 | 27 | 278 / ≈0 | 376 / ≈0 |
| Fe2S2-8e6o-newton | 5 | 19 | 177 / 0.0001 | 117 / 0.0019 |

## Spin audit

These fixed-magnetization ground states fall below the requested spin sector. The gap is the target energy minus the lower energy.

| System | Target S | Lowest ⟨S²⟩ | Gap (mHa) |
|---|---:|---:|---:|
| FeS-2.600 | 2 | 12.0000 | 1.481732 |
| FeS-2.800 | 2 | 12.0000 | 2.427667 |
| FeS-3.000 | 2 | 12.0000 | 3.917402 |
| FeS-3.200 | 2 | 12.0000 | 8.587121 |
| FeS-3.600 | 2 | 12.0000 | 4.301298 |
| FeS-3.700 | 2 | 12.0000 | 3.163387 |
| FeS-4.000 | 2 | 12.0000 | 1.109555 |
| FeS-4.200 | 2 | 12.0000 | 0.435587 |
| FeS-4.500 | 2 | 12.0000 | 0.313099 |
| FeS-4.800 | 2 | 12.0000 | 0.163850 |
| U2-2.000 | 0 | 2.0000 | 12.651527 |

## HamLib v1.1

All entries come from `chemistry/electronic/standard/H2.hdf5`. Counts exclude identity from grouping only.

| Key | Encoding | Terms | QWC settings | Full-space minimum (Ha) |
|---|---|---:|---:|---:|
| `/ham_JW-4` | JW | 15 | 5 | -1.1314597619 |
| `/ham_BK-4` | BK | 15 | 3 | -1.1314597619 |
| `/ham_parity-4` | parity | 15 | 3 | -1.1314597619 |
| `/ham_JW-6` | JW | 62 | 17 | -1.1360548183 |
| `/ham_BK-6` | BK | 62 | 19 | -1.1360548183 |
| `/ham_parity-6` | parity | 62 | 21 | -1.1360548183 |
| `/ham_JW-8` | JW | 185 | 68 | -1.1495389912 |
| `/ham_BK-8` | BK | 185 | 54 | -1.1495389912 |
| `/ham_parity-8` | parity | 185 | 58 | -1.1495389912 |
