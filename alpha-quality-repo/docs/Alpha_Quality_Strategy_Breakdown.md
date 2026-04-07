# Alpha Quality Strategy: A Deep Dive

## 1. The Core Philosophy
The "Midcap Alpha Quality" strategy seeks a specific type of stock: one that is **consistently beating the market** (High Alpha) with **predictable behavior** (Low Residual Volatility). 

It assumes that price trends over the last **21 days** (approx. 1 trading month) will persist into the near future. It ranks stocks by a score that rewards pure performance and penalizes erratic "noise."

---

## 2. The Mathematical Engine: Linear Regression
At the heart of `scanner_v8_final.py` is **Linear Regression**. This is a statistical method used to model the relationship between two variables: the Market (Nifty 50) and the Stock.

### The Equation
$$Y = \beta X + \alpha$$

*   **$X$ (Independent Variable):** The daily returns of the Benchmark (Nifty 50).
*   **$Y$ (Dependent Variable):** The daily returns of the Stock.
*   **$\beta$ (Beta - The Slope):** Sensitivity. If Nifty moves 1%, how much does the stock move?
*   **$\alpha$ (Alpha - The Intercept):** Excess Return. This is the return the stock generates *independent* of the market.

**In Plain English:**  
"If the market stays flat (0% return), how much money does this stock make on its own?" We want this number ($\alpha$) to be positive and high.

---

## 7. The Universe Chain (Midcap Context)
While this is a "Midcap Strategy," the `scanner_v8_final.py` script itself is **universe-agnostic**. It does not check if a stock is a Midcap; it simply processes whatever list it is given. The "Midcap-ness" is enforced by the **Chain of Custody**:

1.  **Step 1: `import_csv_universe.py`**: This is the gatekeeper. It specifically reads `ind_niftymidcap100list.csv`. This is the only place where the "Midcap" constraint is defined.
2.  **Step 2: `update_universe.py`**: This script takes the Midcap list and filters for **Liquidity** (> ₹10 Crores volume). It saves the survivors to `master_universe.txt`.
3.  **Step 3: `scanner_v8_final.py`**: This script reads `master_universe.txt`. It assumes the previous scripts have already done the job of ensuring only liquid Midcap stocks are present.

**Summary:** The strategy is "Midcap" because of the **input data**, not the calculation code.

### Visualizing the Fit
Imagine a scatter plot where every dot is a single day.
*   **X-Axis:** Market Return
*   **Y-Axis:** Stock Return

Linear Regression draws the "Line of Best Fit" through these dots.

---

## 3. The Quality Check: Residual Volatility
A high Alpha isn't enough. A stock might have high Alpha just because it jumped 20% on one lucky news day. We need **consistency**.

### Calculating Residuals
For every day in the 21-day window, we calculate:
$$Residual = \text{Actual Return} - \text{Expected Return}$$
$$\text{Expected Return} = \alpha + (\beta \times \text{Market Return})$$

The **Residual** is the "Surprise" or the "Error." It's the distance between the actual dot and our "Line of Best Fit."

### Standard Deviation (`np.std`)
We take the list of all daily residuals and calculate their **Standard Deviation**.
*   **Standard Deviation** measures the "spread" or "width" of the data.
*   **High Residual Volatility:** The dots are scattered far from the line. The stock is erratic/risky.
*   **Low Residual Volatility:** The dots hug the line tightly. The stock is smooth/predictable.

---

## 4. The "Alpha Quality Score"
This is the final ranking metric:

$$Score = \frac{\alpha}{\text{Residual Volatility}}$$

*   **Numerator ($\alpha$):** We want this High (High Performance).
*   **Denominator (Vol):** We want this Low (Low Noise).
*   **Result:** The highest scores go to stocks that go up consistently, day after day, without wild swings relative to their trend.

---

## 5. Code Logic (`scanner_v8_final.py`) Breakdown

### A. Data Adjustment (`auto_adjust=True`)
When downloading data, the script uses `auto_adjust=True`.
*   **Problem:** Splits (e.g., 2-for-1) and Dividends cause artificial drops in price charts.
*   **Solution:** This feature "back-adjusts" historical prices.
    *   *Example:* If a stock splits 2:1 today (price goes from 100 to 50), the system divides all past prices by 2.
    *   *Result:* The return calculation sees 0% change, preserving the integrity of the math.

### B. The Process
1.  **Ingest:** Reads `master_universe.txt` and ensures `^NSEI` (Nifty 50) is included.
2.  **Download:** Fetches **6 months** of daily OHLCV data to ensure enough buffer for calculations.
3.  **Slice:** Cuts the data to exactly the last **21 trading days**.
4.  **Math Loop:**
    *   Fits the Linear Regression line (`np.polyfit`).
    *   Extracts Alpha (`intercept`).
    *   Calculates Residuals and their Standard Deviation (`np.std`).
    *   Computes `Score = Alpha / Residual Vol`.
5.  **Rank:** Sorts all stocks by Score (Descending) and selects the Top 2.

---

## 6. Strategy Summary
*   **Lookback:** 21 Trading Days.
*   **Benchmark:** Nifty 50 Index.
*   **Selection:** Top 2 stocks with the highest Alpha Quality Score.
*   **Action:** Buy and Hold for the next period (or re-scan daily/weekly depending on execution style).
