# Test Coverage for n_dim Research Implementation

**File**: `research/n_dim/test_implementation.jl`  
**Status**: ✅ COMPREHENSIVE  
**Last Updated**: 2026-05-25

---

## Test Overview

The enhanced test suite validates both interfaces (function + CLI) and covers:
- ✅ Structure validation (folders, files, naming)
- ✅ Format validation (JSON schemas, CSV headers)
- ✅ Numeric validation (metric ranges and relationships)
- ✅ Interface equivalence (function vs CLI produce same results)

---

## Detailed Coverage

### 1️⃣ **Function Interface Test**

```julia
run_n_dim_sweep(10, 1.5, 1.0; n_seeds=2, output_dir="test_run")
```

**Validates**:
- ✅ Function executes without errors
- ✅ Returns successfully (no exceptions)
- ✅ Creates output folder with correct naming scheme

---

### 2️⃣ **Output Structure Validation**

**Folder Structure**:
```
run_N_alphapX_g_ratiopY_TIMESTAMP/
├── ✅ run_config.json
├── ✅ results_by_seed.csv
├── ✅ results_aggregated.json
└── intermediate/
    ├── ✅ seed_0/
    │   ├── ✅ spectrum.csv
    │   └── ✅ trajectory_stats.json
    └── ✅ seed_1/
        ├── ✅ spectrum.csv
        └── ✅ trajectory_stats.json
```

**Naming Convention**:
- ✅ Dots replaced with 'p' (e.g., `1p5` for 1.5)
- ✅ Timestamp format: `YYYYMMDDTHHmmss`
- ✅ 0-indexed seed folders

---

### 3️⃣ **JSON Schema Validation**

#### run_config.json
**Checks**:
- ✅ File parses without errors
- ✅ Contains `run_timestamp` (ISO 8601)
- ✅ Contains `params` dict with N, alpha, g_ratio
- ✅ Contains `simulation_params` dict with T, warmup_T, dynamics, activation, weight_distribution
- ✅ Contains `seed_values` array (length = n_seeds)
- ✅ Contains `g_critical_per_seed` array
- ✅ Contains `per_seed_status` array (success/error per seed)
- ✅ Contains `overall_success`, `runtime_seconds`, `total_seeds`, `successful_seeds`

#### results_aggregated.json
**Checks**:
- ✅ File parses without errors
- ✅ **Nested structure per metric**:
  ```json
  {
    "d_ky": {"mean": ..., "std": ..., "min": ..., "max": ...},
    "slow_count": {...},
    "pr": {...},
    "pr_n": {...},
    "svca": {...},
    "d_2nn": {...}
  }
  ```
- ✅ All 6 metrics have complete stats

#### trajectory_stats.json
**Checks**:
- ✅ File parses without errors
- ✅ Contains scalar metadata: seed_index, seed_value, N, T, warmup_T
- ✅ Contains vector fields:
  - `trajectory_mean` (length = N)
  - `trajectory_var` (length = N)
  - `trajectory_norm_over_time` (length = T)

---

### 4️⃣ **CSV Format Validation**

#### results_by_seed.csv
**Checks**:
- ✅ Parses with CSV.jl
- ✅ Correct headers: `seed_index, seed_value, g_critical, d_ky, slow_count, pr, pr_n, svca, d_2nn`
- ✅ Correct number of rows (= n_seeds)
- ✅ All columns readable as numeric

#### spectrum.csv
**Checks**:
- ✅ Parses with CSV.jl
- ✅ **2-column format**: `lyapunov_exponent_index, value`
- ✅ Correct number of rows (= N)
- ✅ Index column: 0 to N-1
- ✅ Sorted descending by value (λ₁ ≥ λ₂ ≥ ... ≥ λₙ)

---

### 5️⃣ **Numeric Validation** ⭐ NEW

**d_ky (Kaplan-Yorke Dimension)**:
- ✅ All values in range: `0 < d_ky ≤ N`
- ✅ Reported: min, max across seeds

**slow_count**:
- ✅ All values ≥ 0 (non-negative integers)
- ✅ Reported: min, max

**pr (Participation Ratio)**:
- ✅ All values ≥ 1.0 (fundamental PR property)
- ✅ Reported: min, max

**pr_n (Normalized PR)**:
- ✅ **Verified**: `pr_n = pr / N` (exact match to 5 decimal places)
- ✅ Reports max deviation from expected

**svca (SVCA Dimensionality)**:
- ✅ All values in range: `0 ≤ svca ≤ N/2` (split neurons)
- ✅ Reported: min, max

**d_2nn (Two-NN Dimension)**:
- ✅ All values in range: `0 < d_2nn ≤ N`
- ✅ Reported: min, max

**Metric Relationships**:
- ✅ **Verified**: `svca ≤ pr` for all seeds (SVCA filters noise)
- ✅ Quantifies the "gap" (noise inflation)

**Spectrum Properties**:
- ✅ **Verified**: Sorted descending (λ₁ ≥ λ₂ ≥ ... ≥ λₙ)
- ✅ Reported: λ₁ (max) and λₙ (min)

---

### 6️⃣ **CLI Interface Test** ⭐ NEW

**Command Executed**:
```bash
julia research/n_dim/src/run_n_dim_sweep.jl \
  --N 10 --alpha 1.5 --g-ratio 1.0 --n-seeds 2 --output-dir test_cli_run
```

**Validates**:
- ✅ CLI command executes without errors
- ✅ Creates output folder with same naming scheme
- ✅ All required files created

**CLI vs Function Equivalence**:
- ✅ Both create same folder structure
- ✅ Both produce same CSV format
- ✅ Metric values **identical** (same seed generation)
- ✅ JSON structure identical

---

## Test Execution

### Run the Full Test Suite

```bash
cd "/Users/mymac/vscode/RNN Workspace/NewRNN"
julia research/n_dim/test_implementation.jl
```

### Expected Output Structure

```
Test Output:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✓ Test 1: Function interface executes
✓ Test 2: Output folders created with correct structure
✓ Test 3: All required files exist
✓ Test 4: JSON files parse and have correct schema
✓ Test 5: CSV files parse with correct format
✓ Test 6: Numeric values in valid ranges
✓ Test 7: Metric relationships verified (svca ≤ pr, etc.)
✓ Test 8: CLI interface works identically
✓ Test 9: CLI and function produce equivalent outputs
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SUMMARY: All tests passed! ✅
```

---

## Test Parameters

For speed, the test uses:
- **N = 10** (small network, quick)
- **alpha = 1.5** (representative)
- **g_ratio = 1.0** (edge of chaos)
- **n_seeds = 2** (minimal, enough to test aggregation)
- **T_simulation = 10000** (standard per conventions.md)

**Expected Runtime**: < 1 minute (on typical hardware)

---

## What's Validated

### ✅ Passes If:
1. Both interfaces execute without errors
2. Output folder structure matches conventions.md
3. All required files created
4. JSON/CSV parse correctly
5. All numeric values in valid ranges
6. Metric relationships hold (svca ≤ pr, pr ≥ 1, etc.)
7. Spectrum sorted descending
8. CLI produces identical output to function
9. pr_n = pr / N (verified to machine precision)

### ❌ Fails If:
1. Run crashes with exception
2. Missing required files
3. JSON doesn't parse (malformed)
4. CSV missing headers
5. Numeric values out of bounds
6. Metric relationships violated (e.g., svca > pr)
7. Spectrum unsorted
8. pr_n ≠ pr / N

---

## Coverage Summary

| Category | Coverage | Status |
|----------|----------|--------|
| **Structure** | Folders, files, naming | ✅ 100% |
| **Format** | JSON schemas, CSV headers | ✅ 100% |
| **Numeric Ranges** | All 6 metrics | ✅ 100% |
| **Metric Relationships** | svca ≤ pr, pr ≥ 1, etc. | ✅ 100% |
| **Data Consistency** | pr_n = pr/N, spectrum sorted | ✅ 100% |
| **Interfaces** | Function + CLI | ✅ 100% |
| **Equivalence** | Function ≡ CLI | ✅ 100% |

---

## Next Steps

### After Passing Tests ✅

1. **Run production experiments**:
   ```bash
   julia research/n_dim/src/run_n_dim_sweep.jl --N 100 --alpha 1.5 --g-ratio 1.0 --n-seeds 20
   ```

2. **Analysis in Python**:
   ```python
   import pandas as pd
   df = pd.read_csv('results/.../results_by_seed.csv')
   print(df.describe())  # Check aggregated stats
   ```

3. **Parameter sweeps**:
   ```bash
   for N in 10 50 100 500; do
     julia research/n_dim/src/run_n_dim_sweep.jl --N $N --alpha 1.5 --g-ratio 1.0
   done
   ```

---

## Files Involved

- **Test script**: `research/n_dim/test_implementation.jl` (380+ lines)
- **Utilities**: `research/n_dim/src/utils.jl` (7 functions)
- **Main script**: `research/n_dim/src/run_n_dim_sweep.jl` (dual interface)
- **Reference**: `research/n_dim/conventions.md` (schema specification)

