import unittest
import pandas as pd

from src.ratios import calculate_historical_ratios, calculate_valuation_ratios


class RatioCalculationTests(unittest.TestCase):
    def setUp(self):
        periods = [pd.Timestamp("2024-12-31"), pd.Timestamp("2023-12-31")]
        self.income = pd.DataFrame({
            periods[0]: {
                "Total Revenue": 1000.0,
                "Gross Profit": 400.0,
                "Operating Income": 200.0,
                "EBITDA": 250.0,
                "Net Income": 100.0,
                "Cost Of Revenue": 600.0,
                "Interest Expense": -20.0,
                "Tax Provision": 25.0,
                "Pretax Income": 125.0,
            },
            periods[1]: {
                "Total Revenue": 800.0,
                "Gross Profit": 320.0,
                "Operating Income": 150.0,
                "EBITDA": 190.0,
                "Net Income": 80.0,
                "Cost Of Revenue": 480.0,
                "Interest Expense": -15.0,
                "Tax Provision": 20.0,
                "Pretax Income": 100.0,
            },
        })
        self.balance = pd.DataFrame({
            periods[0]: {
                "Total Assets": 2000.0,
                "Stockholders Equity": 1000.0,
                "Current Assets": 700.0,
                "Current Liabilities": 350.0,
                "Cash Cash Equivalents And Short Term Investments": 100.0,
                "Accounts Receivable": 150.0,
                "Inventory": 200.0,
                "Accounts Payable": 120.0,
                "Total Debt": 500.0,
                "Net PPE": 900.0,
            },
            periods[1]: {
                "Total Assets": 1800.0,
                "Stockholders Equity": 900.0,
                "Current Assets": 650.0,
                "Current Liabilities": 325.0,
                "Cash Cash Equivalents And Short Term Investments": 90.0,
                "Accounts Receivable": 140.0,
                "Inventory": 180.0,
                "Accounts Payable": 110.0,
                "Total Debt": 450.0,
                "Net PPE": 850.0,
            },
        })
        self.cashflow = pd.DataFrame({
            periods[0]: {"Operating Cash Flow": 130.0, "Capital Expenditure": -50.0},
            periods[1]: {"Operating Cash Flow": 110.0, "Capital Expenditure": -40.0},
        })

    def test_core_ratios_are_calculated(self):
        ratios = calculate_historical_ratios(self.income, self.balance, self.cashflow)
        latest = ratios.iloc[0]
        self.assertAlmostEqual(latest["Gross profit margin"], 0.40, places=4)
        self.assertAlmostEqual(latest["Operating margin"], 0.20, places=4)
        self.assertAlmostEqual(latest["Net profit margin"], 0.10, places=4)
        self.assertAlmostEqual(latest["Current ratio"], 2.0, places=4)
        self.assertAlmostEqual(latest["Debt-to-equity"], 0.50, places=4)
        self.assertAlmostEqual(latest["Free cash flow margin"], 0.08, places=4)
        self.assertAlmostEqual(latest["Revenue growth"], 0.25, places=4)
        self.assertAlmostEqual(latest["Net income growth"], 0.25, places=4)

    def test_missing_inputs_do_not_create_fabricated_values(self):
        ratios = calculate_historical_ratios(self.income, pd.DataFrame(), pd.DataFrame())
        latest = ratios.iloc[0]
        self.assertTrue(pd.isna(latest["Current ratio"]))

    def test_price_to_book_uses_book_value_per_share(self):
        values = calculate_valuation_ratios({
            "currentPrice": 20.0,
            "bookValue": 5.0,
            "marketCap": 1_000_000.0,
        })
        self.assertAlmostEqual(values["Price / book (P/B)"], 4.0, places=4)


if __name__ == "__main__":
    unittest.main()
