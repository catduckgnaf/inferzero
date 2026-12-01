| Kernel | GPU | Bytes a thread | Forms | Reported in |
|---|---|---|---|---|
| `gemm` | Iris Xe, i7-1355U (Xe-LP) | 3,008-23,040 | 3 | #76 |
| `h8r_weights` | Iris Xe, i7-1355U (Xe-LP) | 13,984-14,496 | 3 | #76 |
| `h8r_colmax` | Iris Xe, i7-1355U (Xe-LP) | 13,216-13,984 | 3 | #76 |
| `h8r_act` | Iris Xe, i7-1355U (Xe-LP) | 12,992 | 2 | #76 |
| `gemm_x8` | A380 (Xe-HPG) | 1,568-9,984 | 8 | #99 |
| `gemm_x8` | 140T (Xe-LPG+) | 1,280-9,888 | 8 | #5 |
| `gdn_recur` | Iris Xe, i7-1355U (Xe-LP) | 7,328-7,456 | 2 | #76 |
| `gemm_xw8` | 140T (Xe-LPG+) | 1,536-7,328 | 5 | #5 |
| `attn_fa` | Iris Xe, i7-1355U (Xe-LP) | 5,056 | 1 | #76 |
| `gemm` | B580 (Xe2-HPG) | 768-4,288 | 8 | #83 |
| `gemm` | Pro B60 (Xe2-HPG) | 768-4,288 | 8 | #114 |
| `gemm` | Pro B70 (Xe2-HPG) | 512-4,224 | 10 | #101, #98 |
| `attn_q8` | Iris Xe, i7-1355U (Xe-LP) | 4,096 | 1 | #76 |
| `gemm` | Pro B50 (Xe2-HPG) | 512-4,096 | 7 | #115 |
| `attn_fa` | A380 (Xe-HPG) | 2,592 | 1 | #99 |
| `attn_fa` | Core Ultra 5 250K Plus (Xe-LPG, Arrow Lake-S) | 2,592 | 1 | #97 |
| `attn_fx` | unknown iGPU (gee456; 16-lane, driver 9175) | 2,496 | 1 | #1 |
| `attn_fx` | Pro B70 (Xe2-HPG) | 2,176 | 1 | #98 |
| `gemm` | A380 (Xe-HPG) | 256-2,080 | 5 | #99 |
| `gdn_conv` | Iris Xe, i7-1355U (Xe-LP) | 1,728-1,920 | 2 | #76 |
| `gemm` | 140T (Xe-LPG+) | 736-1,920 | 3 | #5 |
| `gemm` | A770 (Xe-HPG) | 704-1,920 | 3 | #102, #106 |
| `gdn_conv` | A770 (Xe-HPG) | 1,024-1,792 | 2 | #102, #106 |
| `moe_gateup_q` | A770 (Xe-HPG) | 96-1,792 | 3 | #102, #106 |
| `gdn_conv` | A380 (Xe-HPG) | 1,536-1,728 | 2 | #99 |
| `gdn_conv` | Core Ultra 5 250K Plus (Xe-LPG, Arrow Lake-S) | 1,536-1,728 | 2 | #97 |
| `moe_down_q` | A770 (Xe-HPG) | 96-1,728 | 5 | #102, #106 |
| `moe_gateup_q` | 140T, 285H (Xe-LPG+) | 320-1,696 | 9 | #11 |
| `gdn_conv` | 125H, the laptop (Xe-LPG) | 1,024-1,600 | - | laptop |
| `gdn_conv` | 140T (Xe-LPG+) | 1,024-1,600 | 2 | #5 |
| `gemv_mt` | Pro B70 (Xe2-HPG) | 1,024-1,600 | 4 | #101 |
| `h8r_act` | 125H, the laptop (Xe-LPG) | 1,600 | - | laptop, with ARC_H8_Q2=1 |
| `moe_gateup_q` | 125H, the laptop (Xe-LPG) | 96-1,600 | - | laptop |
| `moe_gateup_q` | 140T (Xe-LPG+) | 96-1,536 | 9 | #5 |
| `attn_gate_h8r` | A380 (Xe-HPG) | 1,344 | 2 | #99 |
| `moe_down_q` | 125H, the laptop (Xe-LPG) | 128-1,248 | - | laptop |
| `attn_q8` | Pro B70 (Xe2-HPG) | 1,152 | 1 | #101 |
| `moe_down_q` | 140T, 285H (Xe-LPG+) | 128-1,152 | 4 | #11 |
| `moe_down_q` | 140T (Xe-LPG+) | 128-1,088 | 5 | #5 |
| `moe_rg` | 125H, the laptop (Xe-LPG) | 768 | - | laptop |
| `moe_rg` | 140T (Xe-LPG+) | 768 | 1 | #5 |
| `gated_norm_quant` | Iris Xe, i7-1355U (Xe-LP) | 640 | 1 | #76 |
| `attn_prep` | Core Ultra 5 250K Plus (Xe-LPG, Arrow Lake-S) | 576 | 1 | #97 |
| `attn_prep` | A380 (Xe-HPG) | 544 | 1 | #99 |
| `attn_prep` | A770 (Xe-HPG) | 288-480 | 1 | #102, #106 |
| `moe_rg` | 140T, 285H (Xe-LPG+) | 320 | 1 | #11 |
| `attn_prep` | 125H, the laptop (Xe-LPG) | 224 | - | laptop |
| `attn_prep` | 140T (Xe-LPG+) | 224 | 1 | #5 |
| `attn_prep` | Iris Xe, i7-1355U (Xe-LP) | 192 | 1 | #76 |
| `h8r_weights` | A380 (Xe-HPG) | 128 | 2 | #99 |
