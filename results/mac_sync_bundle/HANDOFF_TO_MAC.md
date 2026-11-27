# HANDOFF_TO_MAC：單層 MoE FFN End-to-End 實驗（CP padding-free vs padded cuBLAS vs expert loop）

給在 MacBook 上撰寫論文的 Claude。這份文件自包含：先讀第 0 節（有四件事和先前的口頭摘要不同），
再用第 4–8 節的數字。完整原始表格附在文末的附錄 A（由 `moe_e2e_report.py` 產生，未經手改）。

資料來源：repo `gemm-opt-mlir`，main @ `01e23b9` 加上未 commit 的修改；實驗日期 2026-11-27。
重跑：`python3 tools/grouped-gemm-triton/bench/bench_moe_e2e.py`（約 2 分鐘），
再 `python3 tools/grouped-gemm-triton/bench/moe_e2e_report.py results/moe_e2e_breakdown.json results --bundle results/mac_sync_bundle`
（後者不會重寫本檔）。

---

## 0. 先讀：和先前摘要不同的四件事

1. **`d_ff = 1408`，不是 2816。** 2816 是 SwiGLU 的 gate|up 合併投影寬度（`2 * d_ff`）。
   large 配置：`d_model = 2048, d_ff = 1408`，gate&up GEMM 是 2048 → 2816，down GEMM 是 1408 → 2048。
   論文請寫 `d_ff = 1408`。
2. **先前的數字（50/50 PASS、9/10、3.80x、4.85x）來自第一輪實驗，已被本輪取代。**
   第一輪的「Ours」用的是 generator 自帶的 dispatcher，**它本身就有 host sync**（每次 grouped GEMM
   讀回 row counts 來建 worklist），所以它和 per-expert loop 一樣不能被 CUDA Graph 錄製。
   「因為 host sync 而排除 loop」這個論點若套用在第一輪的 Ours 上是不成立的。
   本輪為此新增了**完全沒有 host sync 的 CP 實作 `ours_nosync`**，主表與所有結論都以它為準。
   本輪數字：188/188 PASS；large 配置對 B_static 9/10（最高 4.92x）、對 B_dynamic 9/10（最高 4.49x）。
3. **`B_dynamic`（pad 到 max_p M_p）也有 1 次 host sync**（buffer 大小取決於資料）。
   它不是「與計算圖相容」的實作。eager 表中它照常量測並標註 1 sync；CUDA Graph 表中它是用
   「該次 routing 的 capacity」錄製的 **oracle**（真實部署需要那次 readback，或每種 capacity 各錄一張圖）。
   真正 0 host sync 的只有：`ours_nosync`、`B_static`、`A_nosync`。
4. **eager 模式下，有 host sync 的 `A_oracle_host_sync` 在 large 配置 10/10 都比任何 CP 版本快**
   （ours_nosync 是它的 0.51x–0.88x）。這不能隱藏；論文的立場應該是「它不能被錄進 CUDA Graph、
   會阻塞 host」，並用 CUDA Graph 的實測數字支持（見第 6 節），而不是宣稱 CP 在 eager 下贏過它。

---

## 1. 環境

| 項目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 2080 SUPER（Turing，8 GB；torch 回報 7.6 GB；無 TF32 tensor core 路徑） |
| Driver | 580.196.07 |
| PyTorch | 2.12.0+cu130（CUDA runtime 13.0） |
| Triton | 3.7.0 |
| Python | 3.13.9 |
| OS | Linux 7.0.0-44-generic |
| 精度 | 全部 fp32 IEEE（`allow_tf32=False`；kernel 用 `tl.dot(..., input_precision="ieee")`） |
| 計時 | 6 個 interleaved round × 10 次 = 每格 60 個樣本，取中位數；起始實作每輪輪替 |

模型配置（兩組都是 `num_experts E = 64`、`top_k = 6`、SwiGLU expert）：

| 配置 | d_model | d_ff | gate&up GEMM (K → N) | down GEMM (K → N) | expert 權重 |
|---|---|---|---|---|---|
| large（DeepSeek-MoE / Qwen-MoE 類） | 2048 | 1408 | 2048 → 2816 | 1408 → 2048 | 2.2 GB |
| small | 1024 | 1024 | 1024 → 2048 | 1024 → 1024 | 0.77 GB |

Token 數 `N ∈ {1, 8, 32, 128, 512}`（每個 token 選 6 個 expert，共 `R = 6N` 列）。
Routing：router 是真的 GEMM + top-k + softmax；用 router bias 控制負載分佈：
uniform = bias 0；Zipf = `bias_e = log p_e`，`p_e ∝ rank^-1.2`（rank 隨機排列）。
權重與輸入是合成的高斯亂數（`W ~ N(0, 1/K)`、`x ~ N(0, 1)`），不是真實模型的權重。

實際負載（large；small 幾乎相同）：

| routing | N | 列數 R | max M_p | 空 expert 數 | pad 倍率 dynamic (E·max/R) | pad 倍率 static (E·N/R) |
|---|---|---|---|---|---|---|
| zipf | 1 | 6 | 1 | 58 | 10.7 | 10.7 |
| zipf | 8 | 48 | 8 | 50 | 10.7 | 10.7 |
| zipf | 32 | 192 | 30 | 41 | 10.0 | 10.7 |
| zipf | 128 | 768 | 124 | 22 | 10.3 | 10.7 |
| zipf | 512 | 3072 | 500 | 10 | 10.4 | 10.7 |
| uniform | 1 | 6 | 1 | 58 | 10.7 | 10.7 |
| uniform | 8 | 48 | 3 | 32 | 4.0 | 10.7 |
| uniform | 32 | 192 | 7 | 5 | 2.3 | 10.7 |
| uniform | 128 | 768 | 22 | 0 | 1.8 | 10.7 |
| uniform | 512 | 3072 | 65 | 0 | 1.4 | 10.7 |

Zipf 下熱門 expert 幾乎被每個 token 選到（max M_p ≈ N），所以 dynamic padding 退化成 static padding。

---

## 2. Pipeline：六個階段

```
S1 Router        logits = x @ Wr + bias；(idx, g) = top-k；g = softmax(top-k logits)
S2 Dispatch      依 expert 穩定排序 (t, j) 列 → perm；counts / offsets（CSR 第一層：expert → rows）；
                 src = perm 的反置換（CSR 第二層：token → 它的 top_k 列）；worklist；guard
S3 Gate & Up     h[r] = x[tok[r]] @ Wgu[e]          grouped GEMM #1（gather 在 kernel 內，不搬資料）
S4 SwiGLU        a = silu(h[:, :d_ff]) * h[:, d_ff:]
S5 Down          y[r] = a[r] @ Wd[e]                grouped GEMM #2（identity ids）
S6 Combine       out[t] = Σ_j g[t, j] · y[src[t, j]]   每個輸出列一個 program，每個 cell 只寫一次
```

計時方式：在階段邊界記錄 `torch.cuda.Event`。兩個 event 之間的 span 包含其間的 host 工作，
所以六個階段的和等於 event 總時間。同一次迭代也記錄 host wall clock（JSON 內 `wall`）。
所有實作吃同一個 `x`、同一組權重、同一個 routing。

### 兩層（two-level）分塊策略

- **第一層：依 M_p 分桶（tile 配對）。** Generator 的預設 buckets：
  `M_p ∈ [1,16] → BLOCK_M 16`、`[17,64] → BLOCK_M 64`、`[65,128] → BLOCK_M 128`
  （`BLOCK_N = 64`、`BLOCK_K = 32`；warps 4/4/8）。每個 bucket 一個 `@triton.jit` kernel，各發射一次。
- **第二層：群內切 tile。** 每個 expert 變成 `ceil(M_p / BLOCK_M)` 個 work item `(p, first_row)`；
  kernel 用 `offs_m < rows` 的 mask 處理尾端。只計算實際存在的列：**空 expert 不產生任何 item，
  也不讀它的權重**。
- **超過 scope 的 expert。** 驗證 record 的 scope 是 `M_p ≤ 128`。`M_p > 128`（Zipf N = 512 時 max 500）
  的 expert 被切成 128 列的 item，等價於 `ceil(M_p/128)` 次都在 scope 內、寫入不相交列的呼叫。
- **兩層 CSR 索引**（和上面的分塊是兩回事）：expert → rows（`group_offsets` / `group_rows` /
  `sorted_token_ids`）供兩個 GEMM 使用；token → rows（`src`）供 combine 使用。

### `ours_nosync` 如何做到 0 host sync

- Worklist 在 **device 上**建立，長度固定：每個 bucket 的 item 數取只由 `N` 與 `top_k` 決定的上界
  `min(#candidates, R // BLOCK_M + min(E, R // lo))`。活的 item 用穩定排序排到前面，
  用不到的 item 把 `first_row` 設成 `2^30`（「停放」）。
- Kernel 以新增的 generator 選項 `--skip-empty-items` 產生：`if row0 >= rows: return`，
  停放的 item 在任何 load 之前就返回（該 item 的所有 mask 本來就是 false，所以不寫任何東西）。
  **預設輸出未變**（已確認不加旗標時產生的模組 byte-identical；generator 自己的測試 0 failures）。
- 固定的 launch 長度（large 與 small 相同），三個 bucket 依序：
  N=1: `[6, –, –]`；N=8: `[51, –, –]`；N=32: `[64, 14, –]`；N=128: `[64, 57, 17]`；N=512: `[64, 64, 71]`。
- Guard 改為**延後式**：記憶體不相交在 host 上以指標運算檢查（不需 readback；在 CUDA Graph 下 buffer
  於錄製時固定，所以錄製時的檢查對每次 replay 都成立）；id 範圍與 row count 算成一個 device flag，
  層跑完後才讀。**語意比原本的 guard 弱**：原 guard 在 launch 前拒絕；延後式 guard 是事後偵測。
  所有實驗中 flag 都是 clear。

---

## 3. 實作一覽

| 名稱 | host sync 數 | 可錄進 CUDA Graph | 說明 |
|---|---|---|---|
| `ours_nosync` | 0 | 可（已實測） | CP 產生的 kernel（`--skip-empty-items`）、compact rows、device worklist、延後式 guard、CSR combine。**主表的 Ours。** |
| `B_static` | 0 | 可（已實測） | Padded batched cuBLAS（`torch.bmm`），capacity = N（無損的最壞情況）。含 pad / unpad。 |
| `A_nosync` | 0 | 可（已實測） | 64 個 expert 全部對全部 N 個 token 計算（每 expert 2 次 cuBLAS SGEMM），用 dense gate 矩陣（非 top-k 處為 0）加權。 |
| `B_dynamic` | 1 | 不可（oracle capacity 下才可） | Padded batched cuBLAS，capacity = max_p M_p，需讀回一次。 |
| `ours` | 2（N=512 Zipf 時 8） | 不可 | Generator 自帶的 dispatcher + run-time guard；每次 grouped GEMM 讀回一次。第一輪實驗的「Ours」。 |
| `ours_ng` | 同上 | 不可 | `ours` 但 `check_inputs=False`。 |
| `A_oracle_host_sync` | 1 | **不可** | 列依 expert 排序，讀回 64 個 count，對每個非空 expert 發射 1 次 SGEMM。launch 數取決於資料。 |

`A_oracle_host_sync` 的系統限制：它的 kernel launch 數量與形狀由讀回 host 的 count 決定，
而 CUDA Graph 的 launch 在錄製時就固定；且 readback 會阻塞 host、打斷非同步執行。
不讀回就只能退化成 `A_nosync`（64 個 expert 全算）。

---

## 4. 數值正確性

- **188/188 runs PASS**（2 配置 × 2 routing × 5 N × 7 實作的 eager = 140，加上 2 × 2 × 3 N × 4 的
  CUDA Graph replay 輸出 = 48）。
- 最大 max abs err **4.16e-06**；最大 relative Frobenius err **1.50e-06**；**0 top-k flips**
  （fp32 router 選出的 top-k 集合與 float64 完全一致）。
- Reference：float64、依 fp32 router 的選擇逐 expert 計算。PASS 條件：
  `allclose(rtol = 1e-4, atol = 1e-4 · max|ref|)`。
- `ours_nosync` 的延後式 guard flag 在所有配置都是 clear。
- 這是 kernel 輸出的數值比對，不是形式驗證：這些 shape（E=64、K/N 上千）**沒有對應的 record**
  （record 的成本隨 E·N·K 成長；fixture 是 4×128×8×4）。kernel 與 generator 相同，但論文不能說
  「此 shape 已被驗證」。`--skip-empty-items` 也不在 record 的主張內（平凡地正確，但未經 checker）。

---

## 5. Eager 端到端延遲（ms，CUDA event 六階段總和，中位數）

加速比 = baseline / ours_nosync。最右兩欄是參考（有 host sync）。

### large（d_model = 2048, d_ff = 1408）

| routing | N | ours_nosync | B_static | B_dynamic | A_nosync | vs B_static | vs B_dynamic | vs A_nosync | 參考 ours（dispatcher） | 參考 A_oracle_host_sync |
|---|---|---|---|---|---|---|---|---|---|---|
| zipf | 1 | 2.10 | 6.09 | 6.19 | 7.15 | 2.90x | 2.94x | 3.40x | 1.72 | 1.07 |
| zipf | 8 | 2.98 | 9.62 | 9.74 | 8.21 | 3.22x | 3.26x | 2.75x | 2.61 | 1.94 |
| zipf | 32 | 4.55 | 6.61 | 6.69 | 8.09 | 1.45x | 1.47x | 1.78x | 4.02 | 2.95 |
| zipf | 128 | 7.39 | 15.41 | 15.42 | 16.76 | 2.08x | 2.09x | 2.27x | 7.00 | 5.62 |
| zipf | 512 | 12.95 | 58.29 | 58.14 | 60.96 | 4.50x | 4.49x | 4.71x | 15.48 | 10.51 |
| uniform | 1 | 2.13 | 6.08 | 6.19 | 7.34 | 2.85x | 2.90x | 3.45x | 1.73 | 1.09 |
| uniform | 8 | 4.62 | 9.69 | 6.31 | 8.39 | 2.10x | 1.37x | 1.82x | 4.42 | 3.67 |
| uniform | 32 | 7.16 | 6.63 | 9.78 | 8.22 | **0.93x** | 1.37x | 1.15x | 6.95 | 6.11 |
| uniform | 128 | 8.81 | 15.51 | 6.69 | 16.91 | 1.76x | **0.76x** | 1.92x | 8.54 | 7.66 |
| uniform | 512 | 11.91 | 58.68 | 15.17 | 61.43 | 4.92x | 1.27x | 5.16x | 11.95 | 10.47 |

（上表為四捨五入到 0.01 ms；加速比由未四捨五入的值計算。精確值見附錄 A 與 CSV。）

large 總結（`ours_nosync`）：
- 對 **B_static：9/10 贏**，0.93x–4.92x（輸在 uniform N=32）。
- 對 **B_dynamic：9/10 贏**，0.76x–4.49x（輸在 uniform N=128）。
- 對 **A_nosync：10/10 贏**，1.15x–5.16x。
- 對 **A_oracle_host_sync：0/10**，0.51x–0.88x。

small 總結（`ours_nosync`）：對 B_static 9/10（0.84x–3.67x）；對 B_dynamic **7/10**（0.71x–3.44x；
輸在 uniform N=32、128、512）；對 A_nosync 10/10（1.60x–3.87x）；對 A_oracle_host_sync 3/10（0.54x–1.24x）。

給想引用第一輪說法的人：有 host sync 的 `ours`（dispatcher）在本輪 large 對 B_static 9/10（最高 4.91x）、
對 B_dynamic 9/10（最高 3.76x）、對 A_oracle 0/10（0.62x–0.90x）。

---

## 6. CUDA Graph replay（ms / 整層一次 replay）

每個實作以 `torch.cuda.graph` 在靜態輸入 buffer 上錄一次、replay；replay 的輸出對 float64 驗證全部 PASS。
Triton kernel 的 launch 可被錄進 graph（已實測）。`B_dynamic` 為 oracle capacity。

| 配置 | routing | N | ours_nosync eager | ours_nosync graph | B_static graph | B_dynamic graph（oracle） | A_nosync graph | vs B_static | vs B_dynamic | vs A_nosync | ours：graph 相對 eager |
|---|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 2.101 | 0.589 | 4.850 | 4.850 | 5.997 | 8.23x | 8.23x | 10.17x | 3.56x |
| large | zipf | 8 | 2.984 | 1.247 | 8.332 | 8.362 | 6.599 | 6.68x | 6.71x | 5.29x | 2.39x |
| large | zipf | 32 | 4.547 | 2.346 | 5.391 | 5.371 | 6.871 | 2.30x | 2.29x | 2.93x | 1.94x |
| large | uniform | 1 | 2.131 | 0.590 | 4.850 | 4.851 | 6.016 | 8.22x | 8.22x | 10.20x | 3.61x |
| large | uniform | 8 | 4.616 | 2.602 | 8.335 | 4.917 | 6.609 | 3.20x | 1.89x | 2.54x | 1.77x |
| large | uniform | 32 | 7.155 | 4.831 | 5.393 | 8.421 | 6.864 | 1.12x | 1.74x | 1.42x | 1.48x |
| small | zipf | 1 | 1.950 | 0.297 | 1.839 | 1.839 | 2.271 | 6.19x | 6.20x | 7.65x | 6.57x |
| small | zipf | 8 | 2.106 | 0.580 | 2.210 | 2.206 | 3.275 | 3.81x | 3.81x | 5.65x | 3.63x |
| small | zipf | 32 | 3.326 | 1.327 | 2.341 | 2.344 | 4.059 | 1.76x | 1.77x | 3.06x | 2.51x |
| small | uniform | 1 | 1.964 | 0.298 | 1.837 | 1.840 | 2.340 | 6.16x | 6.17x | 7.85x | 6.59x |
| small | uniform | 8 | 2.786 | 1.093 | 2.211 | 1.877 | 3.282 | 2.02x | 1.72x | 3.00x | 2.55x |
| small | uniform | 32 | 4.156 | 2.007 | 2.343 | 2.251 | 4.067 | 1.17x | 1.12x | 2.03x | 2.07x |

- **CUDA Graph 下 `ours_nosync` 12/12 全贏**：對 B_static 1.12x–8.23x，對 B_dynamic（oracle）1.12x–8.23x，
  對 A_nosync 1.42x–10.20x。
- Graph replay 把 `ours_nosync` 自己加速 1.48x–6.59x（eager 的時間多半是 host 逐一 dispatch 小 op）。
- **跨模式比較**（唯一能公平對 `A_oracle_host_sync` 的說法）：`ours_nosync` 的 graph replay 比
  eager 的 `A_oracle_host_sync` 快 1.26x–1.85x（large，N ≤ 32）與 2.29x–3.55x（small，N ≤ 32）。
  這是「可錄製的實作 vs 不可錄製的實作各自的最佳執行方式」，寫的時候必須講明是跨模式。
- 只量了 N = 1, 8, 32；N ≥ 128 的 graph 數字沒有量，不要外推。

---

## 7. Run-time guard（直接量測，微秒）

在 guard 前後各放一個獨立的 CUDA event（另記 host clock）。
- `ours`：直接呼叫產生模組自己的 `check_disjoint` + id 範圍 readback + `check_token_ids`，
  參數與兩個 grouped GEMM 相同（所有呼叫加總）。
- `ours_nosync`：延後式 guard（host 指標檢查 + 一個 device flag，無 readback）。

| 配置 | routing | N | dispatcher 呼叫數 | ours guard (µs) | 佔 ours E2E % | ours_nosync guard (µs) | 佔 ours_nosync E2E % |
|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 2 | 176 | 10.2 | 273 | 13.0 |
| large | zipf | 8 | 2 | 182 | 7.0 | 294 | 9.9 |
| large | zipf | 32 | 2 | 181 | 4.5 | 323 | 7.1 |
| large | zipf | 128 | 2 | 194 | 2.8 | 344 | 4.7 |
| large | zipf | 512 | 8 | 654 | 4.2 | 343 | 2.6 |
| large | uniform | 1 | 2 | 188 | 10.9 | 295 | 13.8 |
| large | uniform | 8 | 2 | 186 | 4.2 | 294 | 6.4 |
| large | uniform | 32 | 2 | 187 | 2.7 | 322 | 4.5 |
| large | uniform | 128 | 2 | 193 | 2.3 | 346 | 3.9 |
| large | uniform | 512 | 2 | 209 | 1.8 | 342 | 2.9 |

（small 配置的數字幾乎相同：ours 184–200 µs（N=512 Zipf 666 µs），ours_nosync 282–352 µs；見附錄 A 第 4 節。）

注意事項：
- `ours` 的直接量測是**上界**：獨立量測時 guard 自己做一次 readback，而在真正的 dispatcher 裡這次
  readback 和 row count 的 readback 合併成一次。用差值法（`ours` − `ours_ng`）得到的是約 0.1–0.5 ms，
  量級一致。
- Guard 成本與 N 幾乎無關（約 90 µs / 次 grouped GEMM 呼叫）；N=512 Zipf 是 8 次呼叫所以是 654 µs。
- `ours_nosync` 的 eager guard 比較貴（273–346 µs）是因為它是好幾個小的 device op，eager 下每個 op 的
  host dispatch 成本主導；錄進 CUDA Graph 後這部分包含在第 6 節的總時間內，沒有另外拆出來量。

---

## 8. 階段佔比（large，eager，% of E2E）

Dispatch+Guard = S2（B：含 pad；ours_nosync：含 device worklist 與延後式 guard）。

| routing | N | impl | Router % | Dispatch+Guard % | GEMM1+Act+GEMM2 % | Combine % | E2E ms |
|---|---|---|---|---|---|---|---|
| zipf | 1 | ours_nosync | 11 | 60 | 29 | <1 | 2.10 |
| zipf | 8 | ours_nosync | 9 | 48 | 42 | <1 | 2.98 |
| zipf | 32 | ours_nosync | 8 | 41 | 50 | <1 | 4.55 |
| zipf | 128 | ours_nosync | 6 | 30 | 64 | <1 | 7.39 |
| zipf | 512 | ours_nosync | 3 | 17 | 79 | 1 | 12.95 |
| uniform | 1 | ours_nosync | 11 | 61 | 28 | <1 | 2.13 |
| uniform | 8 | ours_nosync | 9 | 34 | 57 | <1 | 4.62 |
| uniform | 32 | ours_nosync | 6 | 27 | 67 | <1 | 7.16 |
| uniform | 128 | ours_nosync | 5 | 25 | 70 | <1 | 8.81 |
| uniform | 512 | ours_nosync | 4 | 19 | 77 | 1 | 11.91 |
| zipf | 512 | B_dynamic | 1 | 3 | 96 | 1 | 58.14 |
| zipf | 512 | B_static | 1 | 3 | 96 | 1 | 58.29 |
| uniform | 512 | B_dynamic | 3 | 7 | 87 | 3 | 15.17 |

（整數百分比取自圖 `fig_moe_e2e_breakdown.pdf`；所有實作、兩個配置、一位小數的完整表在附錄 A 第 6 節，
各階段的 ms 在第 5 節。）

---

## 9. 系統論述要點（寫論文時可用，以及不能說的）

### 可以說，且有數據支持

1. **Padding 的代價是讀權重與做白工，CP 兩者都不做。** 小 batch 時 GEMM 是權重頻寬受限的：
   padded 實作不論 expert 有沒有 token 都要讀全部 64 個 expert 的權重（large 2.2 GB）。
   N=1：`B_static` 的兩個 GEMM 階段約 4.8 ms，`ours_nosync` 約 0.6 ms（只碰 6 個 expert）。
2. **Zipf（真實推論的偏斜負載）讓 dynamic padding 退化成 static padding**（max M_p ≈ N，pad 倍率
   10.0–10.7×），CP 對兩者在 Zipf 下 5/5 全贏：1.45x–4.50x（large）。
3. **CP 是唯一不需要 host sync 又不做白工的實作。** 0-sync 的替代方案只有 `B_static`（pad 到 N）與
   `A_nosync`（64 個 expert 全算），兩者都做 `E·N / R = 10.7×` 的工作量。
4. **CUDA Graph 下優勢放大**：12/12 全贏，最高 8.2x（對 padded）與 10.2x（對 0-sync loop）。
   原因是 eager 下 `ours_nosync` 的 Dispatch+Guard（1.2–2.2 ms，多為 host 逐 op dispatch）在 replay
   下幾乎消失，而 padded baseline 的時間主要是真的 GPU 計算，replay 省不掉。
5. **GEMM 階段本身和 oracle loop 打平**：`ours_nosync` 的 S3+S5 對 `A_oracle_host_sync` 的 S3+S5：
   large N=1 0.60 vs 0.59 ms；large uniform N=512 8.92 vs 8.93 ms；large Zipf N=512 9.92 vs 8.93 ms；
   small uniform N=512 3.26 vs 4.47 ms。eager 下輸給 oracle 的差距幾乎都在 Dispatch（S2：1.26 vs 0.31 ms @ N=1；
   2.22 vs 0.64 ms @ Zipf N=512）。
6. **排除 per-expert host-sync loop 的理由**：它的 launch 數與形狀取決於讀回 host 的 count，
   無法錄進 CUDA Graph，且 readback 阻塞 host、破壞非同步執行。把 readback 拿掉它就變成 `A_nosync`，
   而 `ours_nosync` 對 `A_nosync` 是 eager 10/10、graph 12/12 全贏。

### 輸的地方（必須如實寫）

- **uniform、負載均衡、中等 N**：large uniform N=128 對 B_dynamic 0.76x；large uniform N=32 對
  B_static 0.93x；small uniform N=32/128/512 對 B_dynamic 0.85x/0.72x/0.71x（附錄 A）。
  這時 padding 浪費少（pad 倍率 1.4–2.3×），cuBLAS batched SGEMM 比 Triton 的 fp32 tile kernel 快，
  而且 B_dynamic 還多用了一次 host sync 的資訊。
- **eager 下對 `A_oracle_host_sync`**：large 0/10。
- **小維度時優勢縮小**：權重小，padding 白讀的成本下降。

### 不能說

- 不能說「CP 在 10 組配置贏 9 組，最高 3.80x / 4.85x」——那是第一輪（有 host sync 的 Ours）的數字。
  本輪對應的說法是：**large 配置，0 host sync 的 CP 對 B_static 9/10（最高 4.92x）、對 B_dynamic 9/10
  （最高 4.49x）**。
- 不能說 `B_dynamic` 是「與計算圖相容」。
- 不能說這些 shape 的 kernel 已被形式驗證。
- 不能說 guard 在 `ours_nosync` 中「在 launch 前攔截」——它是延後式的。
- 不能把 CUDA Graph 的結論外推到 N ≥ 128（沒量）。

### 其他限制與已知的量測瑕疵

- 單一 GPU（Turing、fp32、無 TF32）；fp16/bf16 與較新 GPU 未量測。單層、合成權重與合成 routing，
  不是完整模型的推論延遲。
- **S1 router 在各實作中是同一段程式碼，但量到的時間不同**（large Zipf N=1：0.14–0.41 ms）。
  原因未查明（推測與前一次迭代後 host 的狀態有關）。它對小 N 的 eager 總時間有 5–10% 的影響。
- cuBLAS batched 在小 M 時不單調：`B_dynamic` 在 uniform N=32（capacity 7）是 9.78 ms，
  比 N=128（capacity 22）的 6.69 ms 還慢。這是 cuBLAS 的行為，照實量測。
- Baseline 的 pad / unpad / combine 是用 torch op 寫的，不是融合的 kernel；Ours 的 combine 是 harness 裡
  手寫的 Triton kernel（不是 CP 產生的）。Combine 佔比 ≤ 3%，不影響結論。
- `B_dynamic` 在 graph 模式用 oracle capacity，對 baseline 有利。

---

## 10. Bundle 內的檔案

| 檔案 | 內容 |
|---|---|
| `HANDOFF_TO_MAC.md` | 本檔 |
| `table_moe_e2e.tex` | 4 個 `booktabs` 表（需 `\usepackage{booktabs,multirow}`）：`tab:moe-e2e`（large eager）、`tab:moe-e2e-small`、`tab:moe-e2e-graph`、`tab:moe-e2e-breakdown` |
| `fig_moe_e2e_speedup.pdf` | 向量圖：large，ours_nosync 對三個 baseline 的加速比（log 軸，1× 基準線），Zipf / uniform |
| `fig_moe_e2e_breakdown.pdf` | 向量圖：large，階段佔比 100% 堆疊，Ours / B_dynamic / B_static × Zipf / uniform |
| `moe_e2e_breakdown.csv` | 每個（配置, routing, N, 實作）一列：總時間、p10/p90、wall、六階段 ms、佔比、guard、加速比、graph replay、誤差 |
| `moe_e2e_breakdown.json` | 每一筆原始樣本（每階段 60 個）、每 expert 的 row count、環境 |
| `moe_e2e_breakdown.md` | 附錄 A 的原檔 |
| `moe_e2e_cudagraph.csv` | CUDA Graph：eager vs replay |
| `moe_e2e_guard.csv` | Guard 直接量測（event / host / p90） |

Repo 內的對應程式（未 commit）：`tools/grouped-gemm-triton/bench/bench_moe_e2e.py`、
`tools/grouped-gemm-triton/bench/moe_e2e_report.py`、`tools/grouped-gemm-triton/grouped_gemm_triton.py`
（新增 `--skip-empty-items`）。`~/work/llvm-mlir-audit/tools/grouped-gemm-triton/bench/bench_moe_e2e.py`
這個路徑不存在；benchmark 一直都在本 repo。

---

# 附錄 A：完整表格（`moe_e2e_breakdown.md` 原文）

# Single-layer MoE end to end: CP padding-free vs padded batched cuBLAS vs expert loops

GPU NVIDIA GeForce RTX 2080 SUPER (7.6 GB), torch 2.12.0+cu130 (CUDA 13.0), triton 3.7.0, python 3.13.9, fp32 IEEE. E = 64, top_k = 6; configs: large: d_model = 2048, d_ff = 1408 (gate|up width 2816); small: d_model = 1024, d_ff = 1024 (gate|up width 2048). 6 interleaved rounds x 10 iterations, medians; CUDA events at the stage boundaries. Zipf s = 1.2. The kernels' shape is not covered by a record (performance only).

Host syncs (device-to-host readbacks that decide the launches): ours_nosync = 0, B_static = 0, B_dynamic = 1, A_nosync = 0, ours = 2, ours_ng = 2, A_oracle_host_sync = 1 (ours/ours_ng: one per grouped-GEMM call; more calls when an expert has more than 128 rows). Only the implementations with 0 can be captured in a CUDA graph as written.

## 1. Correctness against the float64 reference (same routing)

PASS = allclose(rtol 1e-4, atol 1e-4 * max|ref|). Worst over the implementations of each row: eager = 7 implementations; graph = the replayed output of 4 captured graphs.

| config | routing | N | top-k flips vs f64 | eager max abs err | eager rel Frobenius | graph max abs err | deferred guard flag | verdict |
|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 0 | 1.25e-06 | 1.39e-06 | 1.25e-06 | clear | PASS |
| large | zipf | 8 | 0 | 2.08e-06 | 1.39e-06 | 2.08e-06 | clear | PASS |
| large | zipf | 32 | 0 | 4.16e-06 | 1.38e-06 | 4.16e-06 | clear | PASS |
| large | zipf | 128 | 0 | 3.90e-06 | 1.40e-06 | - | clear | PASS |
| large | zipf | 512 | 0 | 4.02e-06 | 1.42e-06 | - | clear | PASS |
| large | uniform | 1 | 0 | 1.21e-06 | 1.50e-06 | 1.21e-06 | clear | PASS |
| large | uniform | 8 | 0 | 1.94e-06 | 1.44e-06 | 1.94e-06 | clear | PASS |
| large | uniform | 32 | 0 | 1.86e-06 | 1.42e-06 | 1.84e-06 | clear | PASS |
| large | uniform | 128 | 0 | 2.03e-06 | 1.41e-06 | - | clear | PASS |
| large | uniform | 512 | 0 | 2.86e-06 | 1.42e-06 | - | clear | PASS |
| small | zipf | 1 | 0 | 1.13e-06 | 1.07e-06 | 1.13e-06 | clear | PASS |
| small | zipf | 8 | 0 | 1.53e-06 | 1.06e-06 | 1.53e-06 | clear | PASS |
| small | zipf | 32 | 0 | 2.19e-06 | 1.06e-06 | 2.19e-06 | clear | PASS |
| small | zipf | 128 | 0 | 2.31e-06 | 1.04e-06 | - | clear | PASS |
| small | zipf | 512 | 0 | 2.81e-06 | 1.06e-06 | - | clear | PASS |
| small | uniform | 1 | 0 | 8.49e-07 | 9.89e-07 | 8.49e-07 | clear | PASS |
| small | uniform | 8 | 0 | 1.35e-06 | 1.07e-06 | 1.35e-06 | clear | PASS |
| small | uniform | 32 | 0 | 1.61e-06 | 1.06e-06 | 1.61e-06 | clear | PASS |
| small | uniform | 128 | 0 | 1.83e-06 | 1.05e-06 | - | clear | PASS |
| small | uniform | 512 | 0 | 2.00e-06 | 1.07e-06 | - | clear | PASS |

**PASS: 188/188 runs** (eager and graph replay), largest max abs err 4.16e-06, largest relative Frobenius err 1.50e-06, 0 top-k flips.

## 2. End-to-end latency, eager (ms, CUDA-event total of the six stages)

Main comparison: the implementations without a host sync, and B_dynamic (1 sync). Reference columns: the generator's own dispatcher with guards (host syncs) and the host-sync oracle loop. Speedup = baseline / ours_nosync.

| config | routing | N | max M_p | empty | ours_nosync | B_static | B_dynamic | A_nosync | vs B_static | vs B_dynamic | vs A_nosync | ref: ours (dispatcher) | ref: A_oracle_host_sync |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 1 | 58 | 2.101 | 6.088 | 6.187 | 7.149 | 2.90x | 2.94x | 3.40x | 1.720 | 1.068 |
| large | zipf | 8 | 8 | 50 | 2.984 | 9.619 | 9.735 | 8.208 | 3.22x | 3.26x | 2.75x | 2.613 | 1.941 |
| large | zipf | 32 | 30 | 41 | 4.547 | 6.615 | 6.692 | 8.089 | 1.45x | 1.47x | 1.78x | 4.016 | 2.949 |
| large | zipf | 128 | 124 | 22 | 7.395 | 15.407 | 15.419 | 16.759 | 2.08x | 2.09x | 2.27x | 7.000 | 5.617 |
| large | zipf | 512 | 500 | 10 | 12.950 | 58.286 | 58.145 | 60.965 | 4.50x | 4.49x | 4.71x | 15.478 | 10.508 |
| large | uniform | 1 | 1 | 58 | 2.131 | 6.083 | 6.190 | 7.343 | 2.85x | 2.90x | 3.45x | 1.729 | 1.093 |
| large | uniform | 8 | 3 | 32 | 4.616 | 9.685 | 6.309 | 8.387 | 2.10x | 1.37x | 1.82x | 4.418 | 3.672 |
| large | uniform | 32 | 7 | 5 | 7.155 | 6.630 | 9.777 | 8.222 | 0.93x | 1.37x | 1.15x | 6.950 | 6.109 |
| large | uniform | 128 | 22 | 0 | 8.806 | 15.512 | 6.694 | 16.915 | 1.76x | 0.76x | 1.92x | 8.540 | 7.656 |
| large | uniform | 512 | 65 | 0 | 11.915 | 58.680 | 15.173 | 61.431 | 4.92x | 1.27x | 5.16x | 11.947 | 10.474 |
| small | zipf | 1 | 1 | 58 | 1.950 | 2.889 | 2.982 | 7.301 | 1.48x | 1.53x | 3.74x | 1.580 | 1.054 |
| small | zipf | 8 | 8 | 49 | 2.106 | 3.389 | 3.468 | 8.145 | 1.61x | 1.65x | 3.87x | 1.694 | 1.899 |
| small | zipf | 32 | 32 | 33 | 3.326 | 3.488 | 3.599 | 7.738 | 1.05x | 1.08x | 2.33x | 2.962 | 3.035 |
| small | zipf | 128 | 126 | 23 | 4.431 | 6.697 | 6.772 | 7.926 | 1.51x | 1.53x | 1.79x | 3.814 | 3.847 |
| small | zipf | 512 | 498 | 12 | 6.589 | 22.676 | 22.656 | 23.806 | 3.44x | 3.44x | 3.61x | 8.106 | 4.831 |
| small | uniform | 1 | 1 | 58 | 1.964 | 2.866 | 2.968 | 7.256 | 1.46x | 1.51x | 3.70x | 1.587 | 1.053 |
| small | uniform | 8 | 4 | 30 | 2.786 | 3.416 | 3.063 | 8.125 | 1.23x | 1.10x | 2.92x | 2.417 | 3.065 |
| small | uniform | 32 | 8 | 1 | 4.156 | 3.499 | 3.534 | 7.776 | 0.84x | 0.85x | 1.87x | 3.623 | 5.140 |
| small | uniform | 128 | 20 | 0 | 4.948 | 6.690 | 3.548 | 7.928 | 1.35x | 0.72x | 1.60x | 4.653 | 5.608 |
| small | uniform | 512 | 62 | 0 | 6.175 | 22.688 | 4.407 | 23.870 | 3.67x | 0.71x | 3.87x | 5.553 | 5.657 |

**large**: ours_nosync is faster than B_static in 9/10 (range 0.93x to 4.92x); B_dynamic in 9/10 (range 0.76x to 4.49x); A_nosync in 10/10 (range 1.15x to 5.16x); A_oracle_host_sync in 0/10 (range 0.51x to 0.88x);

**small**: ours_nosync is faster than B_static in 9/10 (range 0.84x to 3.67x); B_dynamic in 7/10 (range 0.71x to 3.44x); A_nosync in 10/10 (range 1.60x to 3.87x); A_oracle_host_sync in 3/10 (range 0.54x to 1.24x);

## 3. CUDA graph replay (ms per replay of the whole layer)

Each implementation captured once with torch.cuda.graph on a static input buffer and replayed; the replayed output is checked against float64. B_dynamic is captured with the capacity of this routing (an oracle: its capacity is data-dependent, so a real deployment needs the readback or one graph per capacity). eager = the same implementation in section 2.

| config | routing | N | ours_nosync eager | ours_nosync graph | B_static graph | B_dynamic graph (oracle cap) | A_nosync graph | graph: vs B_static | vs B_dynamic | vs A_nosync | ours graph gain over eager |
|---|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 2.101 | 0.589 | 4.850 | 4.850 | 5.997 | 8.23x | 8.23x | 10.17x | 3.56x |
| large | zipf | 8 | 2.984 | 1.247 | 8.332 | 8.362 | 6.599 | 6.68x | 6.71x | 5.29x | 2.39x |
| large | zipf | 32 | 4.547 | 2.346 | 5.391 | 5.371 | 6.871 | 2.30x | 2.29x | 2.93x | 1.94x |
| large | uniform | 1 | 2.131 | 0.590 | 4.850 | 4.851 | 6.016 | 8.22x | 8.22x | 10.20x | 3.61x |
| large | uniform | 8 | 4.616 | 2.602 | 8.335 | 4.917 | 6.609 | 3.20x | 1.89x | 2.54x | 1.77x |
| large | uniform | 32 | 7.155 | 4.831 | 5.393 | 8.421 | 6.864 | 1.12x | 1.74x | 1.42x | 1.48x |
| small | zipf | 1 | 1.950 | 0.297 | 1.839 | 1.839 | 2.271 | 6.19x | 6.20x | 7.65x | 6.57x |
| small | zipf | 8 | 2.106 | 0.580 | 2.210 | 2.206 | 3.275 | 3.81x | 3.81x | 5.65x | 3.63x |
| small | zipf | 32 | 3.326 | 1.327 | 2.341 | 2.344 | 4.059 | 1.76x | 1.77x | 3.06x | 2.51x |
| small | uniform | 1 | 1.964 | 0.298 | 1.837 | 1.840 | 2.340 | 6.16x | 6.17x | 7.85x | 6.59x |
| small | uniform | 8 | 2.786 | 1.093 | 2.211 | 1.877 | 3.282 | 2.02x | 1.72x | 3.00x | 2.55x |
| small | uniform | 32 | 4.156 | 2.007 | 2.343 | 2.251 | 4.067 | 1.17x | 1.12x | 2.03x | 2.07x |

## 4. Run-time guard, measured directly (us; CUDA-event span / host clock, medians)

ours: the generated module's check_disjoint + id-range readback + check_token_ids with the arguments of both grouped GEMMs (all calls). ours_nosync: the deferred guard (host pointer check + one device flag; no readback). Share = guard / that implementation's end-to-end total.

| config | routing | N | dispatcher calls | ours guard event us | host us | share of ours % | ours_nosync guard event us | host us | share of ours_nosync % |
|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | 2 | 176 | 202 | 10.2 | 273 | 312 | 13.0 |
| large | zipf | 8 | 2 | 182 | 209 | 7.0 | 294 | 335 | 9.9 |
| large | zipf | 32 | 2 | 181 | 208 | 4.5 | 323 | 375 | 7.1 |
| large | zipf | 128 | 2 | 194 | 222 | 2.8 | 344 | 406 | 4.7 |
| large | zipf | 512 | 8 | 654 | 710 | 4.2 | 343 | 403 | 2.6 |
| large | uniform | 1 | 2 | 188 | 215 | 10.9 | 295 | 340 | 13.8 |
| large | uniform | 8 | 2 | 186 | 214 | 4.2 | 294 | 339 | 6.4 |
| large | uniform | 32 | 2 | 187 | 215 | 2.7 | 322 | 376 | 4.5 |
| large | uniform | 128 | 2 | 193 | 221 | 2.3 | 346 | 407 | 3.9 |
| large | uniform | 512 | 2 | 209 | 245 | 1.8 | 342 | 402 | 2.9 |
| small | zipf | 1 | 2 | 184 | 210 | 11.6 | 285 | 325 | 14.6 |
| small | zipf | 8 | 2 | 188 | 215 | 11.1 | 290 | 332 | 13.8 |
| small | zipf | 32 | 2 | 192 | 220 | 6.5 | 329 | 384 | 9.9 |
| small | zipf | 128 | 2 | 191 | 217 | 5.0 | 346 | 406 | 7.8 |
| small | zipf | 512 | 8 | 666 | 721 | 8.2 | 352 | 413 | 5.3 |
| small | uniform | 1 | 2 | 186 | 211 | 11.7 | 285 | 324 | 14.5 |
| small | uniform | 8 | 2 | 187 | 213 | 7.7 | 282 | 320 | 10.1 |
| small | uniform | 32 | 2 | 188 | 216 | 5.2 | 328 | 378 | 7.9 |
| small | uniform | 128 | 2 | 191 | 219 | 4.1 | 340 | 399 | 6.9 |
| small | uniform | 512 | 2 | 200 | 230 | 3.6 | 346 | 408 | 5.6 |

## 5. Stage breakdown, eager (ms)

| config | routing | N | impl | S1 router | S2 dispatch | S3 gate&up | S4 SwiGLU | S5 down | S6 combine | total |
|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | ours_nosync | 0.229 | 1.261 | 0.443 | 0.008 | 0.155 | 0.003 | 2.101 |
| large | zipf | 1 | B_static | 0.411 | 0.824 | 3.250 | 0.008 | 1.581 | 0.014 | 6.088 |
| large | zipf | 1 | B_dynamic | 0.407 | 0.917 | 3.250 | 0.008 | 1.581 | 0.014 | 6.187 |
| large | zipf | 1 | A_nosync | 0.279 | 0.131 | 3.984 | 0.211 | 1.720 | 0.820 | 7.149 |
| large | zipf | 1 | ours | 0.224 | 0.468 | 0.672 | 0.006 | 0.350 | 0.003 | 1.720 |
| large | zipf | 1 | ours_ng | 0.215 | 0.452 | 0.597 | 0.006 | 0.322 | 0.003 | 1.600 |
| large | zipf | 1 | A_oracle_host_sync | 0.135 | 0.314 | 0.430 | 0.006 | 0.162 | 0.020 | 1.068 |
| large | zipf | 8 | ours_nosync | 0.282 | 1.433 | 0.886 | 0.008 | 0.370 | 0.004 | 2.984 |
| large | zipf | 8 | B_static | 0.427 | 0.852 | 5.895 | 0.036 | 2.398 | 0.012 | 9.619 |
| large | zipf | 8 | B_dynamic | 0.427 | 0.950 | 5.911 | 0.036 | 2.398 | 0.012 | 9.735 |
| large | zipf | 8 | A_nosync | 0.295 | 0.131 | 4.018 | 0.488 | 2.296 | 0.983 | 8.208 |
| large | zipf | 8 | ours | 0.268 | 0.553 | 1.163 | 0.007 | 0.612 | 0.004 | 2.613 |
| large | zipf | 8 | ours_ng | 0.270 | 0.541 | 1.077 | 0.007 | 0.586 | 0.004 | 2.481 |
| large | zipf | 8 | A_oracle_host_sync | 0.191 | 0.445 | 0.882 | 0.007 | 0.404 | 0.010 | 1.941 |
| large | zipf | 32 | ours_nosync | 0.381 | 1.869 | 1.518 | 0.014 | 0.754 | 0.006 | 4.547 |
| large | zipf | 32 | B_static | 0.426 | 0.857 | 3.456 | 0.136 | 1.706 | 0.025 | 6.615 |
| large | zipf | 32 | B_dynamic | 0.425 | 0.956 | 3.447 | 0.128 | 1.703 | 0.025 | 6.692 |
| large | zipf | 32 | A_nosync | 0.302 | 0.135 | 3.947 | 0.568 | 2.551 | 0.578 | 8.089 |
| large | zipf | 32 | ours | 0.283 | 0.571 | 1.981 | 0.012 | 1.163 | 0.006 | 4.016 |
| large | zipf | 32 | ours_ng | 0.280 | 0.563 | 1.892 | 0.012 | 1.074 | 0.006 | 3.823 |
| large | zipf | 32 | A_oracle_host_sync | 0.210 | 0.515 | 1.468 | 0.012 | 0.723 | 0.018 | 2.949 |
| large | zipf | 128 | ours_nosync | 0.451 | 2.211 | 3.121 | 0.074 | 1.512 | 0.020 | 7.395 |
| large | zipf | 128 | B_static | 0.439 | 0.889 | 9.031 | 0.534 | 4.412 | 0.101 | 15.407 |
| large | zipf | 128 | B_dynamic | 0.436 | 0.978 | 9.000 | 0.517 | 4.396 | 0.101 | 15.419 |
| large | zipf | 128 | A_nosync | 0.446 | 0.177 | 9.901 | 0.562 | 5.361 | 0.304 | 16.759 |
| large | zipf | 128 | ours | 0.309 | 0.607 | 3.923 | 0.053 | 2.076 | 0.020 | 7.000 |
| large | zipf | 128 | ours_ng | 0.309 | 0.597 | 3.811 | 0.053 | 2.035 | 0.020 | 6.826 |
| large | zipf | 128 | A_oracle_host_sync | 0.335 | 0.602 | 3.062 | 0.052 | 1.489 | 0.068 | 5.617 |
| large | zipf | 512 | ours_nosync | 0.445 | 2.223 | 6.632 | 0.285 | 3.291 | 0.072 | 12.950 |
| large | zipf | 512 | B_static | 0.441 | 1.504 | 36.143 | 2.120 | 17.702 | 0.405 | 58.286 |
| large | zipf | 512 | B_dynamic | 0.432 | 1.584 | 36.010 | 2.070 | 17.664 | 0.404 | 58.145 |
| large | zipf | 512 | A_nosync | 0.442 | 0.174 | 37.638 | 2.419 | 18.274 | 1.990 | 60.965 |
| large | zipf | 512 | ours | 0.280 | 0.866 | 9.020 | 0.224 | 4.948 | 0.132 | 15.478 |
| large | zipf | 512 | ours_ng | 0.284 | 0.863 | 8.760 | 0.235 | 4.800 | 0.130 | 15.087 |
| large | zipf | 512 | A_oracle_host_sync | 0.420 | 0.644 | 5.920 | 0.203 | 3.011 | 0.285 | 10.508 |
| large | uniform | 1 | ours_nosync | 0.230 | 1.293 | 0.445 | 0.007 | 0.155 | 0.003 | 2.131 |
| large | uniform | 1 | B_static | 0.402 | 0.827 | 3.250 | 0.008 | 1.581 | 0.013 | 6.083 |
| large | uniform | 1 | B_dynamic | 0.410 | 0.925 | 3.249 | 0.008 | 1.581 | 0.013 | 6.190 |
| large | uniform | 1 | A_nosync | 0.292 | 0.135 | 4.010 | 0.214 | 1.724 | 0.957 | 7.343 |
| large | uniform | 1 | ours | 0.219 | 0.472 | 0.680 | 0.006 | 0.351 | 0.003 | 1.729 |
| large | uniform | 1 | ours_ng | 0.214 | 0.455 | 0.604 | 0.006 | 0.325 | 0.003 | 1.615 |
| large | uniform | 1 | A_oracle_host_sync | 0.142 | 0.325 | 0.428 | 0.006 | 0.162 | 0.030 | 1.093 |
| large | uniform | 8 | ours_nosync | 0.404 | 1.588 | 1.781 | 0.009 | 0.821 | 0.004 | 4.616 |
| large | uniform | 8 | B_static | 0.423 | 0.862 | 5.918 | 0.036 | 2.424 | 0.012 | 9.685 |
| large | uniform | 8 | B_dynamic | 0.428 | 0.957 | 3.288 | 0.012 | 1.606 | 0.012 | 6.309 |
| large | uniform | 8 | A_nosync | 0.306 | 0.137 | 4.028 | 0.612 | 2.306 | 0.989 | 8.387 |
| large | uniform | 8 | ours | 0.318 | 0.648 | 2.161 | 0.007 | 1.285 | 0.004 | 4.418 |
| large | uniform | 8 | ours_ng | 0.318 | 0.643 | 2.069 | 0.007 | 1.240 | 0.004 | 4.280 |
| large | uniform | 8 | A_oracle_host_sync | 0.247 | 0.540 | 1.976 | 0.007 | 0.892 | 0.010 | 3.672 |
| large | uniform | 32 | ours_nosync | 0.442 | 1.923 | 3.204 | 0.014 | 1.564 | 0.006 | 7.155 |
| large | uniform | 32 | B_static | 0.432 | 0.874 | 3.458 | 0.136 | 1.707 | 0.025 | 6.630 |
| large | uniform | 32 | B_dynamic | 0.436 | 0.961 | 5.921 | 0.030 | 2.403 | 0.024 | 9.777 |
| large | uniform | 32 | A_nosync | 0.303 | 0.136 | 3.954 | 0.642 | 2.559 | 0.625 | 8.222 |
| large | uniform | 32 | ours | 0.382 | 0.693 | 3.626 | 0.012 | 2.226 | 0.006 | 6.950 |
| large | uniform | 32 | ours_ng | 0.385 | 0.688 | 3.546 | 0.011 | 2.196 | 0.006 | 6.845 |
| large | uniform | 32 | A_oracle_host_sync | 0.330 | 0.606 | 3.430 | 0.011 | 1.712 | 0.018 | 6.109 |
| large | uniform | 128 | ours_nosync | 0.442 | 2.223 | 3.986 | 0.073 | 2.056 | 0.018 | 8.806 |
| large | uniform | 128 | B_static | 0.440 | 0.895 | 9.100 | 0.533 | 4.450 | 0.101 | 15.512 |
| large | uniform | 128 | B_dynamic | 0.437 | 0.968 | 3.412 | 0.094 | 1.682 | 0.100 | 6.694 |
| large | uniform | 128 | A_nosync | 0.436 | 0.176 | 9.997 | 0.564 | 5.410 | 0.306 | 16.915 |
| large | uniform | 128 | ours | 0.318 | 0.619 | 4.803 | 0.051 | 2.719 | 0.019 | 8.540 |
| large | uniform | 128 | ours_ng | 0.319 | 0.624 | 4.714 | 0.051 | 2.690 | 0.018 | 8.411 |
| large | uniform | 128 | A_oracle_host_sync | 0.375 | 0.624 | 4.196 | 0.052 | 2.334 | 0.068 | 7.656 |
| large | uniform | 512 | ours_nosync | 0.443 | 2.206 | 5.664 | 0.283 | 3.251 | 0.072 | 11.915 |
| large | uniform | 512 | B_static | 0.437 | 1.500 | 36.391 | 2.118 | 17.833 | 0.403 | 58.680 |
| large | uniform | 512 | B_dynamic | 0.437 | 1.071 | 8.673 | 0.271 | 4.337 | 0.403 | 15.173 |
| large | uniform | 512 | A_nosync | 0.442 | 0.176 | 37.947 | 2.423 | 18.436 | 1.989 | 61.431 |
| large | uniform | 512 | ours | 0.313 | 0.727 | 6.321 | 0.302 | 4.076 | 0.186 | 11.947 |
| large | uniform | 512 | ours_ng | 0.313 | 0.719 | 6.199 | 0.305 | 3.964 | 0.185 | 11.707 |
| large | uniform | 512 | A_oracle_host_sync | 0.420 | 0.639 | 5.682 | 0.202 | 3.248 | 0.282 | 10.474 |
| small | zipf | 1 | ours_nosync | 0.221 | 1.238 | 0.246 | 0.063 | 0.133 | 0.053 | 1.950 |
| small | zipf | 1 | B_static | 0.296 | 0.748 | 1.239 | 0.008 | 0.580 | 0.015 | 2.889 |
| small | zipf | 1 | B_dynamic | 0.297 | 0.842 | 1.242 | 0.008 | 0.580 | 0.015 | 2.982 |
| small | zipf | 1 | A_nosync | 0.286 | 0.134 | 1.561 | 2.473 | 1.643 | 1.197 | 7.301 |
| small | zipf | 1 | ours | 0.213 | 0.453 | 0.464 | 0.044 | 0.342 | 0.061 | 1.580 |
| small | zipf | 1 | ours_ng | 0.196 | 0.431 | 0.398 | 0.037 | 0.299 | 0.057 | 1.427 |
| small | zipf | 1 | A_oracle_host_sync | 0.133 | 0.311 | 0.220 | 0.091 | 0.201 | 0.095 | 1.054 |
| small | zipf | 8 | ours_nosync | 0.238 | 1.273 | 0.422 | 0.008 | 0.159 | 0.004 | 2.106 |
| small | zipf | 8 | B_static | 0.357 | 0.822 | 1.583 | 0.024 | 0.606 | 0.010 | 3.389 |
| small | zipf | 8 | B_dynamic | 0.348 | 0.911 | 1.576 | 0.024 | 0.606 | 0.011 | 3.468 |
| small | zipf | 8 | A_nosync | 0.300 | 0.135 | 1.992 | 2.628 | 1.865 | 1.214 | 8.145 |
| small | zipf | 8 | ours | 0.230 | 0.468 | 0.646 | 0.006 | 0.340 | 0.003 | 1.694 |
| small | zipf | 8 | ours_ng | 0.219 | 0.454 | 0.581 | 0.006 | 0.316 | 0.004 | 1.582 |
| small | zipf | 8 | A_oracle_host_sync | 0.184 | 0.432 | 0.532 | 0.112 | 0.507 | 0.133 | 1.899 |
| small | zipf | 32 | ours_nosync | 0.284 | 1.738 | 0.848 | 0.012 | 0.431 | 0.004 | 3.326 |
| small | zipf | 32 | B_static | 0.369 | 0.829 | 1.350 | 0.100 | 0.829 | 0.016 | 3.488 |
| small | zipf | 32 | B_dynamic | 0.369 | 0.930 | 1.353 | 0.100 | 0.829 | 0.016 | 3.599 |
| small | zipf | 32 | A_nosync | 0.303 | 0.134 | 2.053 | 2.397 | 1.703 | 1.145 | 7.738 |
| small | zipf | 32 | ours | 0.266 | 0.546 | 1.200 | 0.082 | 0.825 | 0.053 | 2.962 |
| small | zipf | 32 | ours_ng | 0.265 | 0.541 | 1.108 | 0.074 | 0.749 | 0.047 | 2.800 |
| small | zipf | 32 | A_oracle_host_sync | 0.203 | 0.489 | 1.037 | 0.142 | 0.975 | 0.186 | 3.035 |
| small | zipf | 128 | ours_nosync | 0.335 | 2.139 | 1.258 | 0.050 | 0.641 | 0.009 | 4.431 |
| small | zipf | 128 | B_static | 0.432 | 0.876 | 3.316 | 0.389 | 1.628 | 0.056 | 6.697 |
| small | zipf | 128 | B_dynamic | 0.433 | 0.968 | 3.305 | 0.383 | 1.624 | 0.056 | 6.772 |
| small | zipf | 128 | A_nosync | 0.301 | 0.133 | 4.038 | 0.488 | 2.659 | 0.314 | 7.926 |
| small | zipf | 128 | ours | 0.279 | 0.569 | 1.746 | 0.039 | 1.169 | 0.010 | 3.814 |
| small | zipf | 128 | ours_ng | 0.277 | 0.569 | 1.664 | 0.039 | 1.082 | 0.009 | 3.645 |
| small | zipf | 128 | A_oracle_host_sync | 0.214 | 0.498 | 1.411 | 0.171 | 1.321 | 0.220 | 3.847 |
| small | zipf | 512 | ours_nosync | 0.446 | 2.236 | 2.458 | 0.209 | 1.191 | 0.039 | 6.589 |
| small | zipf | 512 | B_static | 0.431 | 1.098 | 12.969 | 1.543 | 6.464 | 0.198 | 22.676 |
| small | zipf | 512 | B_dynamic | 0.441 | 1.185 | 12.907 | 1.501 | 6.436 | 0.198 | 22.656 |
| small | zipf | 512 | A_nosync | 0.449 | 0.177 | 13.899 | 1.630 | 6.963 | 0.684 | 23.806 |
| small | zipf | 512 | ours | 0.274 | 0.862 | 3.965 | 0.239 | 2.639 | 0.127 | 8.106 |
| small | zipf | 512 | ours_ng | 0.281 | 0.861 | 3.787 | 0.248 | 2.477 | 0.120 | 7.771 |
| small | zipf | 512 | A_oracle_host_sync | 0.218 | 0.517 | 2.412 | 0.146 | 1.403 | 0.135 | 4.831 |
| small | uniform | 1 | ours_nosync | 0.218 | 1.244 | 0.244 | 0.072 | 0.132 | 0.053 | 1.964 |
| small | uniform | 1 | B_static | 0.297 | 0.735 | 1.238 | 0.007 | 0.580 | 0.013 | 2.866 |
| small | uniform | 1 | B_dynamic | 0.296 | 0.833 | 1.243 | 0.008 | 0.580 | 0.013 | 2.968 |
| small | uniform | 1 | A_nosync | 0.285 | 0.132 | 1.581 | 2.445 | 1.625 | 1.186 | 7.256 |
| small | uniform | 1 | ours | 0.208 | 0.453 | 0.467 | 0.048 | 0.344 | 0.064 | 1.587 |
| small | uniform | 1 | ours_ng | 0.196 | 0.425 | 0.390 | 0.043 | 0.296 | 0.061 | 1.423 |
| small | uniform | 1 | A_oracle_host_sync | 0.135 | 0.311 | 0.221 | 0.087 | 0.199 | 0.094 | 1.053 |
| small | uniform | 8 | ours_nosync | 0.271 | 1.407 | 0.778 | 0.008 | 0.326 | 0.004 | 2.786 |
| small | uniform | 8 | B_static | 0.356 | 0.813 | 1.602 | 0.025 | 0.606 | 0.010 | 3.416 |
| small | uniform | 8 | B_dynamic | 0.316 | 0.872 | 1.265 | 0.012 | 0.590 | 0.010 | 3.063 |
| small | uniform | 8 | A_nosync | 0.296 | 0.133 | 2.004 | 2.630 | 1.859 | 1.210 | 8.125 |
| small | uniform | 8 | ours | 0.252 | 0.528 | 1.064 | 0.006 | 0.563 | 0.004 | 2.417 |
| small | uniform | 8 | ours_ng | 0.255 | 0.525 | 0.980 | 0.007 | 0.538 | 0.004 | 2.311 |
| small | uniform | 8 | A_oracle_host_sync | 0.208 | 0.483 | 1.012 | 0.139 | 1.029 | 0.185 | 3.065 |
| small | uniform | 32 | ours_nosync | 0.340 | 1.849 | 1.340 | 0.012 | 0.615 | 0.005 | 4.156 |
| small | uniform | 32 | B_static | 0.360 | 0.829 | 1.351 | 0.100 | 0.833 | 0.016 | 3.499 |
| small | uniform | 32 | B_dynamic | 0.363 | 0.918 | 1.601 | 0.024 | 0.606 | 0.016 | 3.534 |
| small | uniform | 32 | A_nosync | 0.302 | 0.134 | 2.063 | 2.398 | 1.711 | 1.174 | 7.776 |
| small | uniform | 32 | ours | 0.298 | 0.609 | 1.721 | 0.010 | 0.983 | 0.005 | 3.623 |
| small | uniform | 32 | ours_ng | 0.297 | 0.598 | 1.623 | 0.010 | 0.950 | 0.005 | 3.487 |
| small | uniform | 32 | A_oracle_host_sync | 0.223 | 0.511 | 1.885 | 0.200 | 2.028 | 0.280 | 5.140 |
| small | uniform | 128 | ours_nosync | 0.374 | 2.149 | 1.562 | 0.049 | 0.815 | 0.010 | 4.948 |
| small | uniform | 128 | B_static | 0.426 | 0.861 | 3.322 | 0.389 | 1.629 | 0.055 | 6.690 |
| small | uniform | 128 | B_dynamic | 0.369 | 0.915 | 1.327 | 0.063 | 0.823 | 0.054 | 3.548 |
| small | uniform | 128 | A_nosync | 0.298 | 0.134 | 4.022 | 0.488 | 2.656 | 0.330 | 7.928 |
| small | uniform | 128 | ours | 0.289 | 0.585 | 2.054 | 0.206 | 1.400 | 0.125 | 4.653 |
| small | uniform | 128 | ours_ng | 0.288 | 0.580 | 1.948 | 0.201 | 1.297 | 0.118 | 4.445 |
| small | uniform | 128 | A_oracle_host_sync | 0.223 | 0.510 | 2.262 | 0.215 | 2.098 | 0.285 | 5.608 |
| small | uniform | 512 | ours_nosync | 0.437 | 2.225 | 2.114 | 0.207 | 1.148 | 0.038 | 6.175 |
| small | uniform | 512 | B_static | 0.439 | 1.098 | 12.972 | 1.543 | 6.469 | 0.197 | 22.688 |
| small | uniform | 512 | B_dynamic | 0.419 | 0.952 | 1.756 | 0.190 | 0.897 | 0.195 | 4.407 |
| small | uniform | 512 | A_nosync | 0.444 | 0.176 | 13.964 | 1.629 | 6.968 | 0.684 | 23.870 |
| small | uniform | 512 | ours | 0.346 | 0.761 | 2.502 | 0.146 | 1.757 | 0.037 | 5.553 |
| small | uniform | 512 | ours_ng | 0.342 | 0.759 | 2.380 | 0.147 | 1.707 | 0.037 | 5.384 |
| small | uniform | 512 | A_oracle_host_sync | 0.219 | 0.512 | 2.768 | 0.147 | 1.707 | 0.302 | 5.657 |

## 6. Grouped shares, eager (% of the sum of the stage medians)

Router = S1. Dispatch+Guard = S2 (B: with the pad; ours_nosync: with the device worklists and the deferred guard), and for ours (dispatcher) plus the directly measured guard time of section 4, taken out of S3 + S5. GEMM1+Act+GEMM2 = S3 + S4 + S5. Combine = S6 (B: with the unpad).

| config | routing | N | impl | Router % | Dispatch+Guard % | GEMM1+Act+GEMM2 % | Combine % | Router ms | Dispatch+Guard ms | GEMM ms | Combine ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| large | zipf | 1 | ours_nosync | 10.9 | 60.1 | 28.9 | 0.1 | 0.229 | 1.261 | 0.606 | 0.003 |
| large | zipf | 1 | B_static | 6.7 | 13.5 | 79.5 | 0.2 | 0.411 | 0.824 | 4.839 | 0.014 |
| large | zipf | 1 | B_dynamic | 6.6 | 14.8 | 78.3 | 0.2 | 0.407 | 0.917 | 4.839 | 0.014 |
| large | zipf | 1 | A_nosync | 3.9 | 1.8 | 82.8 | 11.5 | 0.279 | 0.131 | 5.915 | 0.820 |
| large | zipf | 1 | ours | 13.0 | 37.4 | 49.4 | 0.2 | 0.224 | 0.644 | 0.851 | 0.003 |
| large | zipf | 1 | A_oracle_host_sync | 12.7 | 29.4 | 56.1 | 1.8 | 0.135 | 0.314 | 0.599 | 0.020 |
| large | zipf | 8 | ours_nosync | 9.5 | 48.0 | 42.4 | 0.1 | 0.282 | 1.433 | 1.264 | 0.004 |
| large | zipf | 8 | B_static | 4.4 | 8.9 | 86.6 | 0.1 | 0.427 | 0.852 | 8.329 | 0.012 |
| large | zipf | 8 | B_dynamic | 4.4 | 9.8 | 85.7 | 0.1 | 0.427 | 0.950 | 8.345 | 0.012 |
| large | zipf | 8 | A_nosync | 3.6 | 1.6 | 82.8 | 12.0 | 0.295 | 0.131 | 6.802 | 0.983 |
| large | zipf | 8 | ours | 10.3 | 28.2 | 61.4 | 0.2 | 0.268 | 0.735 | 1.601 | 0.004 |
| large | zipf | 8 | A_oracle_host_sync | 9.8 | 22.9 | 66.7 | 0.5 | 0.191 | 0.445 | 1.293 | 0.010 |
| large | zipf | 32 | ours_nosync | 8.4 | 41.1 | 50.3 | 0.1 | 0.381 | 1.869 | 2.286 | 0.006 |
| large | zipf | 32 | B_static | 6.4 | 13.0 | 80.2 | 0.4 | 0.426 | 0.857 | 5.298 | 0.025 |
| large | zipf | 32 | B_dynamic | 6.4 | 14.3 | 79.0 | 0.4 | 0.425 | 0.956 | 5.278 | 0.025 |
| large | zipf | 32 | A_nosync | 3.7 | 1.7 | 87.4 | 7.1 | 0.302 | 0.135 | 7.066 | 0.578 |
| large | zipf | 32 | ours | 7.0 | 18.7 | 74.1 | 0.2 | 0.283 | 0.751 | 2.975 | 0.006 |
| large | zipf | 32 | A_oracle_host_sync | 7.1 | 17.5 | 74.8 | 0.6 | 0.210 | 0.515 | 2.203 | 0.018 |
| large | zipf | 128 | ours_nosync | 6.1 | 29.9 | 63.7 | 0.3 | 0.451 | 2.211 | 4.707 | 0.020 |
| large | zipf | 128 | B_static | 2.8 | 5.8 | 90.7 | 0.7 | 0.439 | 0.889 | 13.978 | 0.101 |
| large | zipf | 128 | B_dynamic | 2.8 | 6.3 | 90.2 | 0.7 | 0.436 | 0.978 | 13.913 | 0.101 |
| large | zipf | 128 | A_nosync | 2.7 | 1.1 | 94.5 | 1.8 | 0.446 | 0.177 | 15.824 | 0.304 |
| large | zipf | 128 | ours | 4.4 | 11.5 | 83.8 | 0.3 | 0.309 | 0.801 | 5.858 | 0.020 |
| large | zipf | 128 | A_oracle_host_sync | 6.0 | 10.7 | 82.1 | 1.2 | 0.335 | 0.602 | 4.603 | 0.068 |
| large | zipf | 512 | ours_nosync | 3.4 | 17.2 | 78.8 | 0.6 | 0.445 | 2.223 | 10.208 | 0.072 |
| large | zipf | 512 | B_static | 0.8 | 2.6 | 96.0 | 0.7 | 0.441 | 1.504 | 55.964 | 0.405 |
| large | zipf | 512 | B_dynamic | 0.7 | 2.7 | 95.8 | 0.7 | 0.432 | 1.584 | 55.744 | 0.404 |
| large | zipf | 512 | A_nosync | 0.7 | 0.3 | 95.7 | 3.3 | 0.442 | 0.174 | 58.331 | 1.990 |
| large | zipf | 512 | ours | 1.8 | 9.8 | 87.5 | 0.9 | 0.280 | 1.520 | 13.537 | 0.132 |
| large | zipf | 512 | A_oracle_host_sync | 4.0 | 6.1 | 87.1 | 2.7 | 0.420 | 0.644 | 9.134 | 0.285 |
| large | uniform | 1 | ours_nosync | 10.8 | 60.6 | 28.5 | 0.1 | 0.230 | 1.293 | 0.607 | 0.003 |
| large | uniform | 1 | B_static | 6.6 | 13.6 | 79.6 | 0.2 | 0.402 | 0.827 | 4.839 | 0.013 |
| large | uniform | 1 | B_dynamic | 6.6 | 15.0 | 78.2 | 0.2 | 0.410 | 0.925 | 4.837 | 0.013 |
| large | uniform | 1 | A_nosync | 4.0 | 1.8 | 81.1 | 13.1 | 0.292 | 0.135 | 5.948 | 0.957 |
| large | uniform | 1 | ours | 12.7 | 38.1 | 49.0 | 0.2 | 0.219 | 0.660 | 0.849 | 0.003 |
| large | uniform | 1 | A_oracle_host_sync | 13.0 | 29.7 | 54.5 | 2.8 | 0.142 | 0.325 | 0.596 | 0.030 |
| large | uniform | 8 | ours_nosync | 8.8 | 34.5 | 56.7 | 0.1 | 0.404 | 1.588 | 2.611 | 0.004 |
| large | uniform | 8 | B_static | 4.4 | 8.9 | 86.6 | 0.1 | 0.423 | 0.862 | 8.378 | 0.012 |
| large | uniform | 8 | B_dynamic | 6.8 | 15.2 | 77.8 | 0.2 | 0.428 | 0.957 | 4.905 | 0.012 |
| large | uniform | 8 | A_nosync | 3.7 | 1.6 | 82.9 | 11.8 | 0.306 | 0.137 | 6.945 | 0.989 |
| large | uniform | 8 | ours | 7.2 | 18.9 | 73.9 | 0.1 | 0.318 | 0.834 | 3.267 | 0.004 |
| large | uniform | 8 | A_oracle_host_sync | 6.7 | 14.7 | 78.3 | 0.3 | 0.247 | 0.540 | 2.876 | 0.010 |
| large | uniform | 32 | ours_nosync | 6.2 | 26.9 | 66.8 | 0.1 | 0.442 | 1.923 | 4.782 | 0.006 |
| large | uniform | 32 | B_static | 6.5 | 13.2 | 79.9 | 0.4 | 0.432 | 0.874 | 5.300 | 0.025 |
| large | uniform | 32 | B_dynamic | 4.5 | 9.8 | 85.5 | 0.2 | 0.436 | 0.961 | 8.354 | 0.024 |
| large | uniform | 32 | A_nosync | 3.7 | 1.7 | 87.0 | 7.6 | 0.303 | 0.136 | 7.155 | 0.625 |
| large | uniform | 32 | ours | 5.5 | 12.7 | 81.7 | 0.1 | 0.382 | 0.880 | 5.677 | 0.006 |
| large | uniform | 32 | A_oracle_host_sync | 5.4 | 9.9 | 84.4 | 0.3 | 0.330 | 0.606 | 5.154 | 0.018 |
| large | uniform | 128 | ours_nosync | 5.0 | 25.3 | 69.5 | 0.2 | 0.442 | 2.223 | 6.115 | 0.018 |
| large | uniform | 128 | B_static | 2.8 | 5.8 | 90.7 | 0.7 | 0.440 | 0.895 | 14.083 | 0.101 |
| large | uniform | 128 | B_dynamic | 6.5 | 14.5 | 77.5 | 1.5 | 0.437 | 0.968 | 5.188 | 0.100 |
| large | uniform | 128 | A_nosync | 2.6 | 1.0 | 94.6 | 1.8 | 0.436 | 0.176 | 15.971 | 0.306 |
| large | uniform | 128 | ours | 3.7 | 9.5 | 86.5 | 0.2 | 0.318 | 0.812 | 7.379 | 0.019 |
| large | uniform | 128 | A_oracle_host_sync | 4.9 | 8.2 | 86.0 | 0.9 | 0.375 | 0.624 | 6.582 | 0.068 |
| large | uniform | 512 | ours_nosync | 3.7 | 18.5 | 77.2 | 0.6 | 0.443 | 2.206 | 9.198 | 0.072 |
| large | uniform | 512 | B_static | 0.7 | 2.6 | 96.0 | 0.7 | 0.437 | 1.500 | 56.341 | 0.403 |
| large | uniform | 512 | B_dynamic | 2.9 | 7.0 | 87.4 | 2.7 | 0.437 | 1.071 | 13.281 | 0.403 |
| large | uniform | 512 | A_nosync | 0.7 | 0.3 | 95.8 | 3.2 | 0.442 | 0.176 | 58.806 | 1.989 |
| large | uniform | 512 | ours | 2.6 | 7.8 | 88.0 | 1.6 | 0.313 | 0.936 | 10.490 | 0.186 |
| large | uniform | 512 | A_oracle_host_sync | 4.0 | 6.1 | 87.2 | 2.7 | 0.420 | 0.639 | 9.131 | 0.282 |
| small | zipf | 1 | ours_nosync | 11.3 | 63.4 | 22.6 | 2.7 | 0.221 | 1.238 | 0.442 | 0.053 |
| small | zipf | 1 | B_static | 10.3 | 25.9 | 63.3 | 0.5 | 0.296 | 0.748 | 1.827 | 0.015 |
| small | zipf | 1 | B_dynamic | 9.9 | 28.2 | 61.3 | 0.5 | 0.297 | 0.842 | 1.830 | 0.015 |
| small | zipf | 1 | A_nosync | 3.9 | 1.8 | 77.8 | 16.4 | 0.286 | 0.134 | 5.678 | 1.197 |
| small | zipf | 1 | ours | 13.5 | 40.4 | 42.2 | 3.9 | 0.213 | 0.637 | 0.665 | 0.061 |
| small | zipf | 1 | A_oracle_host_sync | 12.7 | 29.6 | 48.7 | 9.0 | 0.133 | 0.311 | 0.512 | 0.095 |
| small | zipf | 8 | ours_nosync | 11.3 | 60.5 | 28.0 | 0.2 | 0.238 | 1.273 | 0.589 | 0.004 |
| small | zipf | 8 | B_static | 10.5 | 24.2 | 65.1 | 0.3 | 0.357 | 0.822 | 2.213 | 0.010 |
| small | zipf | 8 | B_dynamic | 10.0 | 26.2 | 63.5 | 0.3 | 0.348 | 0.911 | 2.206 | 0.011 |
| small | zipf | 8 | A_nosync | 3.7 | 1.7 | 79.7 | 14.9 | 0.300 | 0.135 | 6.485 | 1.214 |
| small | zipf | 8 | ours | 13.6 | 38.7 | 47.5 | 0.2 | 0.230 | 0.656 | 0.805 | 0.003 |
| small | zipf | 8 | A_oracle_host_sync | 9.7 | 22.7 | 60.6 | 7.0 | 0.184 | 0.432 | 1.151 | 0.133 |
| small | zipf | 32 | ours_nosync | 8.6 | 52.4 | 38.9 | 0.1 | 0.284 | 1.738 | 1.291 | 0.004 |
| small | zipf | 32 | B_static | 10.6 | 23.7 | 65.3 | 0.5 | 0.369 | 0.829 | 2.279 | 0.016 |
| small | zipf | 32 | B_dynamic | 10.3 | 25.8 | 63.4 | 0.5 | 0.369 | 0.930 | 2.283 | 0.016 |
| small | zipf | 32 | A_nosync | 3.9 | 1.7 | 79.5 | 14.8 | 0.303 | 0.134 | 6.153 | 1.145 |
| small | zipf | 32 | ours | 9.0 | 24.8 | 64.4 | 1.8 | 0.266 | 0.738 | 1.916 | 0.053 |
| small | zipf | 32 | A_oracle_host_sync | 6.7 | 16.1 | 71.0 | 6.1 | 0.203 | 0.489 | 2.154 | 0.186 |
| small | zipf | 128 | ours_nosync | 7.6 | 48.3 | 44.0 | 0.2 | 0.335 | 2.139 | 1.949 | 0.009 |
| small | zipf | 128 | B_static | 6.5 | 13.1 | 79.6 | 0.8 | 0.432 | 0.876 | 5.333 | 0.056 |
| small | zipf | 128 | B_dynamic | 6.4 | 14.3 | 78.5 | 0.8 | 0.433 | 0.968 | 5.312 | 0.056 |
| small | zipf | 128 | A_nosync | 3.8 | 1.7 | 90.6 | 4.0 | 0.301 | 0.133 | 7.185 | 0.314 |
| small | zipf | 128 | ours | 7.3 | 19.9 | 72.5 | 0.3 | 0.279 | 0.760 | 2.764 | 0.010 |
| small | zipf | 128 | A_oracle_host_sync | 5.6 | 13.0 | 75.7 | 5.7 | 0.214 | 0.498 | 2.903 | 0.220 |
| small | zipf | 512 | ours_nosync | 6.8 | 34.0 | 58.6 | 0.6 | 0.446 | 2.236 | 3.858 | 0.039 |
| small | zipf | 512 | B_static | 1.9 | 4.8 | 92.4 | 0.9 | 0.431 | 1.098 | 20.975 | 0.198 |
| small | zipf | 512 | B_dynamic | 1.9 | 5.2 | 92.0 | 0.9 | 0.441 | 1.185 | 20.845 | 0.198 |
| small | zipf | 512 | A_nosync | 1.9 | 0.7 | 94.5 | 2.9 | 0.449 | 0.177 | 22.492 | 0.684 |
| small | zipf | 512 | ours | 3.4 | 18.8 | 76.2 | 1.6 | 0.274 | 1.528 | 6.176 | 0.127 |
| small | zipf | 512 | A_oracle_host_sync | 4.5 | 10.7 | 82.0 | 2.8 | 0.218 | 0.517 | 3.961 | 0.135 |
| small | uniform | 1 | ours_nosync | 11.1 | 63.4 | 22.8 | 2.7 | 0.218 | 1.244 | 0.447 | 0.053 |
| small | uniform | 1 | B_static | 10.4 | 25.6 | 63.6 | 0.5 | 0.297 | 0.735 | 1.825 | 0.013 |
| small | uniform | 1 | B_dynamic | 10.0 | 28.0 | 61.6 | 0.4 | 0.296 | 0.833 | 1.830 | 0.013 |
| small | uniform | 1 | A_nosync | 3.9 | 1.8 | 77.9 | 16.4 | 0.285 | 0.132 | 5.651 | 1.186 |
| small | uniform | 1 | ours | 13.2 | 40.3 | 42.5 | 4.1 | 0.208 | 0.638 | 0.673 | 0.064 |
| small | uniform | 1 | A_oracle_host_sync | 12.9 | 29.7 | 48.4 | 9.0 | 0.135 | 0.311 | 0.507 | 0.094 |
| small | uniform | 8 | ours_nosync | 9.7 | 50.4 | 39.8 | 0.1 | 0.271 | 1.407 | 1.112 | 0.004 |
| small | uniform | 8 | B_static | 10.4 | 23.8 | 65.4 | 0.3 | 0.356 | 0.813 | 2.233 | 0.010 |
| small | uniform | 8 | B_dynamic | 10.3 | 28.4 | 60.9 | 0.3 | 0.316 | 0.872 | 1.867 | 0.010 |
| small | uniform | 8 | A_nosync | 3.6 | 1.6 | 79.8 | 14.9 | 0.296 | 0.133 | 6.493 | 1.210 |
| small | uniform | 8 | ours | 10.4 | 29.6 | 59.9 | 0.2 | 0.252 | 0.714 | 1.447 | 0.004 |
| small | uniform | 8 | A_oracle_host_sync | 6.8 | 15.8 | 71.3 | 6.1 | 0.208 | 0.483 | 2.180 | 0.185 |
| small | uniform | 32 | ours_nosync | 8.2 | 44.4 | 47.3 | 0.1 | 0.340 | 1.849 | 1.968 | 0.005 |
| small | uniform | 32 | B_static | 10.3 | 23.8 | 65.5 | 0.5 | 0.360 | 0.829 | 2.285 | 0.016 |
| small | uniform | 32 | B_dynamic | 10.3 | 26.0 | 63.2 | 0.5 | 0.363 | 0.918 | 2.231 | 0.016 |
| small | uniform | 32 | A_nosync | 3.9 | 1.7 | 79.3 | 15.1 | 0.302 | 0.134 | 6.172 | 1.174 |
| small | uniform | 32 | ours | 8.2 | 22.0 | 69.7 | 0.1 | 0.298 | 0.797 | 2.526 | 0.005 |
| small | uniform | 32 | A_oracle_host_sync | 4.4 | 10.0 | 80.2 | 5.5 | 0.223 | 0.511 | 4.113 | 0.280 |
| small | uniform | 128 | ours_nosync | 7.5 | 43.3 | 48.9 | 0.2 | 0.374 | 2.149 | 2.426 | 0.010 |
| small | uniform | 128 | B_static | 6.4 | 12.9 | 79.9 | 0.8 | 0.426 | 0.861 | 5.341 | 0.055 |
| small | uniform | 128 | B_dynamic | 10.4 | 25.8 | 62.3 | 1.5 | 0.369 | 0.915 | 2.214 | 0.054 |
| small | uniform | 128 | A_nosync | 3.8 | 1.7 | 90.4 | 4.2 | 0.298 | 0.134 | 7.165 | 0.330 |
| small | uniform | 128 | ours | 6.2 | 16.7 | 74.5 | 2.7 | 0.289 | 0.776 | 3.468 | 0.125 |
| small | uniform | 128 | A_oracle_host_sync | 4.0 | 9.1 | 81.8 | 5.1 | 0.223 | 0.510 | 4.575 | 0.285 |
| small | uniform | 512 | ours_nosync | 7.1 | 36.1 | 56.2 | 0.6 | 0.437 | 2.225 | 3.469 | 0.038 |
| small | uniform | 512 | B_static | 1.9 | 4.8 | 92.4 | 0.9 | 0.439 | 1.098 | 20.984 | 0.197 |
| small | uniform | 512 | B_dynamic | 9.5 | 21.6 | 64.5 | 4.4 | 0.419 | 0.952 | 2.843 | 0.195 |
| small | uniform | 512 | A_nosync | 1.9 | 0.7 | 94.5 | 2.9 | 0.444 | 0.176 | 22.561 | 0.684 |
| small | uniform | 512 | ours | 6.2 | 17.3 | 75.8 | 0.7 | 0.346 | 0.961 | 4.205 | 0.037 |
| small | uniform | 512 | A_oracle_host_sync | 3.9 | 9.0 | 81.7 | 5.3 | 0.219 | 0.512 | 4.621 | 0.302 |
