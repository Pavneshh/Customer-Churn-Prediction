
USE customer_churn;

-- 1. Overall churn rate
SELECT
    COUNT(*) AS total_customers,
    SUM(Churn = 'Yes') AS churned_customers,
    ROUND(100 * AVG(Churn = 'Yes'), 2) AS churn_rate
FROM telco_customers;

-- 2. Contract-wise churn rate
SELECT
    Contract,
    COUNT(*) AS total_customers,
    SUM(Churn = 'Yes') AS churned_customers,
    ROUND(100 * AVG(Churn = 'Yes'), 2) AS churn_rate
FROM telco_customers
GROUP BY Contract
ORDER BY churn_rate DESC;

-- 3. Payment method-wise churn
SELECT
    PaymentMethod,
    COUNT(*) AS total_customers,
    ROUND(100 * AVG(Churn = 'Yes'), 2) AS churn_rate
FROM telco_customers
GROUP BY PaymentMethod
ORDER BY churn_rate DESC;

-- 4. Tenure band analysis
SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE '49-72 Months'
    END AS tenure_group,
    COUNT(*) AS total_customers,
    ROUND(100 * AVG(Churn = 'Yes'), 2) AS churn_rate
FROM telco_customers
GROUP BY tenure_group
ORDER BY MIN(tenure);