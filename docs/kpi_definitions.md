# KPI Definitions

## Average Order Value (AOV)
- Definition: AOV = SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT OrderID)
- Purpose: Measures the average monetary value per order.
- Calculation: Sum of all line items (after discount) divided by the number of unique orders.
- Use Case: Track customer spending patterns and pricing effectiveness.

## Gross Margin
- Definition: GM = SUM((UnitPrice - CostOfGoods) * Quantity * (1 - Discount))
- Purpose: Measures total profit before operating expenses.
- Cost Approximation: If CostOfGoods is missing, use 70% of UnitPrice as proxy.
- Calculation: For each order detail, multiply (price - cost) by quantity, apply discount, then sum.
- Use Case: Identify which products/categories are most profitable.

## Revenue
- Definition: Revenue = SUM(UnitPrice * Quantity * (1 - Discount))
- Purpose: Measures total sales value.
- Time-based: Can be filtered by date range, category, region.
- Use Case: Track sales trends and top-performing products.

## Customer Lifetime Value (CLV)
- Definition: CLV = SUM(Revenue) per customer across all orders.
- Purpose: Identify high-value customers for retention.
- Calculation: Group orders by customer, sum their revenue.
- Use Case: Segment customers and tailor marketing.
