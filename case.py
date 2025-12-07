"""
Monte Carlo Simulation for Grocery Store Customer Spending Analysis
This script simulates daily customer spending across four product categories
and analyzes revenue fluctuation using risk analysis techniques.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# STEP 1: Define Model Parameters
# ============================================================================

print("="*80)
print("MONTE CARLO SIMULATION: GROCERY STORE CUSTOMER SPENDING ANALYSIS")
print("="*80)
print("\nSTEP 1: Model Parameters Definition")
print("-" * 80)

# Customer parameters
avg_customers_per_day = 220

# Category 1: Fresh Baked Goods
baked_prob = 0.30  # 30% of shoppers
baked_min = 3.00   # Uniform distribution minimum
baked_max = 19.00  # Uniform distribution maximum

# Category 2: Meat and Dairy
meat_prob = 0.70   # 70% of shoppers
meat_mean = 21.00  # Normal distribution mean
meat_std = 5.27    # Normal distribution standard deviation

# Category 3: Produce
produce_prob = 0.80  # 80% of shoppers
produce_mean = 15.00 # Normal distribution mean
produce_std = 2.31   # Normal distribution standard deviation

# Category 4: Frozen Food
frozen_prob = 0.65   # 65% of shoppers
frozen_min = 7.25    # Uniform distribution minimum
frozen_max = 28.50   # Uniform distribution maximum

# Simulation parameters
num_simulations = 10000  # Number of days to simulate

print(f"Average customers per day: {avg_customers_per_day}")
print(f"\nCategory Parameters:")
print(f"  1. Baked Goods: {baked_prob*100}% purchase, Uniform[${baked_min}, ${baked_max}]")
print(f"  2. Meat & Dairy: {meat_prob*100}% purchase, Normal(μ=${meat_mean}, σ=${meat_std})")
print(f"  3. Produce: {produce_prob*100}% purchase, Normal(μ=${produce_mean}, σ=${produce_std})")
print(f"  4. Frozen Food: {frozen_prob*100}% purchase, Uniform[${frozen_min}, ${frozen_max}]")
print(f"\nNumber of simulations: {num_simulations:,} days")

# ============================================================================
# STEP 2: Simulate Single Customer Spending Function
# ============================================================================

def simulate_customer_spending():
    """
    Simulate spending for a single customer across all categories.
    Returns total spending and breakdown by category.
    """
    total = 0
    breakdown = {'baked': 0, 'meat': 0, 'produce': 0, 'frozen': 0}
    
    # Baked Goods (Uniform distribution)
    if np.random.random() < baked_prob:
        spending = np.random.uniform(baked_min, baked_max)
        breakdown['baked'] = spending
        total += spending
    
    # Meat and Dairy (Normal distribution)
    if np.random.random() < meat_prob:
        spending = np.random.normal(meat_mean, meat_std)
        spending = max(0, spending)  # Ensure non-negative
        breakdown['meat'] = spending
        total += spending
    
    # Produce (Normal distribution)
    if np.random.random() < produce_prob:
        spending = np.random.normal(produce_mean, produce_std)
        spending = max(0, spending)  # Ensure non-negative
        breakdown['produce'] = spending
        total += spending
    
    # Frozen Food (Uniform distribution)
    if np.random.random() < frozen_prob:
        spending = np.random.uniform(frozen_min, frozen_max)
        breakdown['frozen'] = spending
        total += spending
    
    return total, breakdown

# ============================================================================
# STEP 3: Run Monte Carlo Simulation
# ============================================================================

print("\n" + "="*80)
print("STEP 2: Running Monte Carlo Simulation")
print("-" * 80)

# Storage for simulation results
daily_revenues = []
daily_baked = []
daily_meat = []
daily_produce = []
daily_frozen = []
daily_customers = []

# Run simulation for each day
for sim in range(num_simulations):
    # Simulate number of customers (could add variability here)
    num_customers = avg_customers_per_day
    
    # Track daily totals
    day_revenue = 0
    day_baked = 0
    day_meat = 0
    day_produce = 0
    day_frozen = 0
    
    # Simulate each customer
    for customer in range(num_customers):
        total, breakdown = simulate_customer_spending()
        day_revenue += total
        day_baked += breakdown['baked']
        day_meat += breakdown['meat']
        day_produce += breakdown['produce']
        day_frozen += breakdown['frozen']
    
    # Store results
    daily_revenues.append(day_revenue)
    daily_baked.append(day_baked)
    daily_meat.append(day_meat)
    daily_produce.append(day_produce)
    daily_frozen.append(day_frozen)
    daily_customers.append(num_customers)
    
    # Progress indicator
    if (sim + 1) % 2000 == 0:
        print(f"  Completed {sim + 1:,} / {num_simulations:,} simulations...")

print(f"✓ Simulation complete: {num_simulations:,} days simulated")

# ============================================================================
# STEP 4: Statistical Analysis
# ============================================================================

print("\n" + "="*80)
print("STEP 3: Statistical Analysis of Results")
print("-" * 80)

# Convert to numpy arrays for analysis
daily_revenues = np.array(daily_revenues)
daily_baked = np.array(daily_baked)
daily_meat = np.array(daily_meat)
daily_produce = np.array(daily_produce)
daily_frozen = np.array(daily_frozen)

# Calculate statistics
revenue_mean = np.mean(daily_revenues)
revenue_std = np.std(daily_revenues)
revenue_min = np.min(daily_revenues)
revenue_max = np.max(daily_revenues)
revenue_median = np.median(daily_revenues)

# Percentiles for risk analysis
percentile_5 = np.percentile(daily_revenues, 5)
percentile_25 = np.percentile(daily_revenues, 25)
percentile_75 = np.percentile(daily_revenues, 75)
percentile_95 = np.percentile(daily_revenues, 95)

# Coefficient of variation
cv = (revenue_std / revenue_mean) * 100

print("\nDaily Revenue Statistics:")
print(f"  Mean:              ${revenue_mean:,.2f}")
print(f"  Median:            ${revenue_median:,.2f}")
print(f"  Standard Deviation: ${revenue_std:,.2f}")
print(f"  Coefficient of Variation: {cv:.2f}%")
print(f"  Minimum:           ${revenue_min:,.2f}")
print(f"  Maximum:           ${revenue_max:,.2f}")
print(f"  Range:             ${revenue_max - revenue_min:,.2f}")

print("\nRisk Analysis - Revenue Percentiles:")
print(f"  5th Percentile:    ${percentile_5:,.2f}")
print(f"  25th Percentile:   ${percentile_25:,.2f}")
print(f"  50th Percentile:   ${revenue_median:,.2f}")
print(f"  75th Percentile:   ${percentile_75:,.2f}")
print(f"  95th Percentile:   ${percentile_95:,.2f}")

# Category breakdown
print("\nAverage Daily Revenue by Category:")
print(f"  Baked Goods:       ${np.mean(daily_baked):,.2f} ({np.mean(daily_baked)/revenue_mean*100:.1f}%)")
print(f"  Meat & Dairy:      ${np.mean(daily_meat):,.2f} ({np.mean(daily_meat)/revenue_mean*100:.1f}%)")
print(f"  Produce:           ${np.mean(daily_produce):,.2f} ({np.mean(daily_produce)/revenue_mean*100:.1f}%)")
print(f"  Frozen Food:       ${np.mean(daily_frozen):,.2f} ({np.mean(daily_frozen)/revenue_mean*100:.1f}%)")

# Value at Risk (VaR) analysis
var_95 = revenue_mean - percentile_5
var_99 = revenue_mean - np.percentile(daily_revenues, 1)

print("\nValue at Risk (VaR) Analysis:")
print(f"  95% VaR: ${var_95:,.2f} (5% chance of losing this much or more from mean)")
print(f"  99% VaR: ${var_99:,.2f} (1% chance of losing this much or more from mean)")

# Probability of revenue thresholds
threshold_5000 = np.sum(daily_revenues >= 5000) / num_simulations * 100
threshold_6000 = np.sum(daily_revenues >= 6000) / num_simulations * 100
threshold_7000 = np.sum(daily_revenues >= 7000) / num_simulations * 100

print("\nProbability of Achieving Revenue Thresholds:")
print(f"  P(Revenue ≥ $5,000): {threshold_5000:.2f}%")
print(f"  P(Revenue ≥ $6,000): {threshold_6000:.2f}%")
print(f"  P(Revenue ≥ $7,000): {threshold_7000:.2f}%")

# ============================================================================
# STEP 5: Create Visualizations
# ============================================================================

print("\n" + "="*80)
print("STEP 4: Creating Visualizations")
print("-" * 80)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

# Create comprehensive visualization
fig = plt.figure(figsize=(16, 12))

# 1. Histogram of Daily Revenue with Distribution Fit
ax1 = plt.subplot(3, 3, 1)
plt.hist(daily_revenues, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
mu, sigma = stats.norm.fit(daily_revenues)
x = np.linspace(daily_revenues.min(), daily_revenues.max(), 100)
plt.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label=f'Normal fit: μ=${mu:.0f}, σ=${sigma:.0f}')
plt.axvline(revenue_mean, color='green', linestyle='--', linewidth=2, label=f'Mean: ${revenue_mean:.0f}')
plt.axvline(revenue_median, color='orange', linestyle='--', linewidth=2, label=f'Median: ${revenue_median:.0f}')
plt.xlabel('Daily Revenue ($)', fontsize=10, fontweight='bold')
plt.ylabel('Probability Density', fontsize=10, fontweight='bold')
plt.title('Distribution of Daily Revenue', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Box Plot of Daily Revenue
ax2 = plt.subplot(3, 3, 2)
bp = plt.boxplot([daily_revenues], vert=True, patch_artist=True, widths=0.6)
bp['boxes'][0].set_facecolor('lightblue')
bp['boxes'][0].set_edgecolor('black')
bp['medians'][0].set_color('red')
bp['medians'][0].set_linewidth(2)
plt.ylabel('Daily Revenue ($)', fontsize=10, fontweight='bold')
plt.title('Daily Revenue Box Plot', fontsize=12, fontweight='bold')
plt.xticks([1], ['Daily Revenue'])
plt.grid(True, alpha=0.3, axis='y')

# 3. Cumulative Distribution Function
ax3 = plt.subplot(3, 3, 3)
sorted_revenues = np.sort(daily_revenues)
cumulative_prob = np.arange(1, len(sorted_revenues) + 1) / len(sorted_revenues)
plt.plot(sorted_revenues, cumulative_prob, linewidth=2, color='darkblue')
plt.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='50th Percentile')
plt.axhline(0.95, color='orange', linestyle='--', alpha=0.5, label='95th Percentile')
plt.axhline(0.05, color='green', linestyle='--', alpha=0.5, label='5th Percentile')
plt.xlabel('Daily Revenue ($)', fontsize=10, fontweight='bold')
plt.ylabel('Cumulative Probability', fontsize=10, fontweight='bold')
plt.title('Cumulative Distribution Function', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Revenue by Category - Bar Chart
ax4 = plt.subplot(3, 3, 4)
categories = ['Baked\nGoods', 'Meat &\nDairy', 'Produce', 'Frozen\nFood']
avg_revenues = [np.mean(daily_baked), np.mean(daily_meat), np.mean(daily_produce), np.mean(daily_frozen)]
colors = ['wheat', 'salmon', 'lightgreen', 'lightblue']
bars = plt.bar(categories, avg_revenues, color=colors, edgecolor='black', linewidth=1.5)
plt.ylabel('Average Daily Revenue ($)', fontsize=10, fontweight='bold')
plt.title('Average Revenue by Product Category', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')
# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'${height:,.0f}',
            ha='center', va='bottom', fontweight='bold')

# 5. Revenue by Category - Pie Chart
ax5 = plt.subplot(3, 3, 5)
plt.pie(avg_revenues, labels=categories, colors=colors, autopct='%1.1f%%',
        startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
plt.title('Revenue Distribution by Category', fontsize=12, fontweight='bold')

# 6. Time Series Simulation (first 100 days)
ax6 = plt.subplot(3, 3, 6)
days_to_plot = min(100, num_simulations)
plt.plot(range(1, days_to_plot + 1), daily_revenues[:days_to_plot], 
         linewidth=1, alpha=0.7, color='steelblue')
plt.axhline(revenue_mean, color='red', linestyle='--', linewidth=2, label=f'Mean: ${revenue_mean:.0f}')
plt.fill_between(range(1, days_to_plot + 1), 
                 revenue_mean - revenue_std, 
                 revenue_mean + revenue_std, 
                 alpha=0.2, color='gray', label='±1 Std Dev')
plt.xlabel('Day', fontsize=10, fontweight='bold')
plt.ylabel('Daily Revenue ($)', fontsize=10, fontweight='bold')
plt.title(f'Revenue Fluctuation (First {days_to_plot} Days)', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# 7. Violin Plot by Category
ax7 = plt.subplot(3, 3, 7)
data_for_violin = [daily_baked, daily_meat, daily_produce, daily_frozen]
parts = plt.violinplot(data_for_violin, positions=[1, 2, 3, 4], showmeans=True, showmedians=True)
plt.xticks([1, 2, 3, 4], ['Baked\nGoods', 'Meat &\nDairy', 'Produce', 'Frozen\nFood'])
plt.ylabel('Daily Revenue ($)', fontsize=10, fontweight='bold')
plt.title('Revenue Distribution by Category (Violin Plot)', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')

# 8. Percentile Analysis
ax8 = plt.subplot(3, 3, 8)
percentiles = [5, 10, 25, 50, 75, 90, 95]
percentile_values = [np.percentile(daily_revenues, p) for p in percentiles]
plt.plot(percentiles, percentile_values, marker='o', linewidth=2, markersize=8, color='darkgreen')
plt.xlabel('Percentile', fontsize=10, fontweight='bold')
plt.ylabel('Revenue ($)', fontsize=10, fontweight='bold')
plt.title('Revenue Percentile Analysis', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
for i, (p, v) in enumerate(zip(percentiles, percentile_values)):
    plt.text(p, v, f'${v:.0f}', ha='center', va='bottom', fontsize=8)

# 9. Risk Analysis - Probability of Revenue Ranges
ax9 = plt.subplot(3, 3, 9)
bins_ranges = [(0, 5000), (5000, 5500), (5500, 6000), (6000, 6500), (6500, 7000), (7000, 10000)]
labels = ['<$5k', '$5-5.5k', '$5.5-6k', '$6-6.5k', '$6.5-7k', '>$7k']
probabilities = []
for low, high in bins_ranges:
    prob = np.sum((daily_revenues >= low) & (daily_revenues < high)) / num_simulations * 100
    probabilities.append(prob)
bars = plt.bar(labels, probabilities, color='coral', edgecolor='black', linewidth=1.5)
plt.ylabel('Probability (%)', fontsize=10, fontweight='bold')
plt.xlabel('Revenue Range', fontsize=10, fontweight='bold')
plt.title('Probability of Revenue Ranges', fontsize=12, fontweight='bold')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}%',
            ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/ubuntu/grocery_monte_carlo_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Comprehensive visualization saved: grocery_monte_carlo_analysis.png")

# ============================================================================
# STEP 6: Create Summary Report DataFrame
# ============================================================================

print("\n" + "="*80)
print("STEP 5: Creating Summary Report")
print("-" * 80)

# Create summary statistics dataframe
summary_stats = pd.DataFrame({
    'Metric': ['Mean', 'Median', 'Std Deviation', 'Minimum', 'Maximum', 
               '5th Percentile', '25th Percentile', '75th Percentile', '95th Percentile',
               'Coefficient of Variation (%)'],
    'Total Revenue': [revenue_mean, revenue_median, revenue_std, revenue_min, revenue_max,
                      percentile_5, percentile_25, percentile_75, percentile_95, cv]
})

# Category breakdown
category_summary = pd.DataFrame({
    'Category': ['Baked Goods', 'Meat & Dairy', 'Produce', 'Frozen Food'],
    'Avg Daily Revenue': [np.mean(daily_baked), np.mean(daily_meat), 
                          np.mean(daily_produce), np.mean(daily_frozen)],
    'Std Deviation': [np.std(daily_baked), np.std(daily_meat), 
                      np.std(daily_produce), np.std(daily_frozen)],
    'Percentage of Total': [np.mean(daily_baked)/revenue_mean*100, 
                           np.mean(daily_meat)/revenue_mean*100,
                           np.mean(daily_produce)/revenue_mean*100, 
                           np.mean(daily_frozen)/revenue_mean*100]
})

# Save to CSV
summary_stats.to_csv('/home/ubuntu/revenue_summary_statistics.csv', index=False)
category_summary.to_csv('/home/ubuntu/category_breakdown.csv', index=False)

print("✓ Summary statistics saved: revenue_summary_statistics.csv")
print("✓ Category breakdown saved: category_breakdown.csv")

# Create detailed simulation results (sample)
simulation_results = pd.DataFrame({
    'Day': range(1, min(1001, num_simulations + 1)),
    'Total_Revenue': daily_revenues[:min(1000, num_simulations)],
    'Baked_Goods': daily_baked[:min(1000, num_simulations)],
    'Meat_Dairy': daily_meat[:min(1000, num_simulations)],
    'Produce': daily_produce[:min(1000, num_simulations)],
    'Frozen_Food': daily_frozen[:min(1000, num_simulations)]
})

simulation_results.to_csv('/home/ubuntu/simulation_results_sample.csv', index=False)
print("✓ Simulation results (first 1000 days) saved: simulation_results_sample.csv")

print("\n" + "="*80)
print("SIMULATION COMPLETE")
print("="*80)
print(f"\nKey Findings:")
print(f"  • Expected daily revenue: ${revenue_mean:,.2f} ± ${revenue_std:,.2f}")
print(f"  • 90% of days will have revenue between ${percentile_5:,.2f} and ${percentile_95:,.2f}")
print(f"  • Meat & Dairy contributes the most ({np.mean(daily_meat)/revenue_mean*100:.1f}% of total revenue)")
print(f"  • Revenue variability (CV): {cv:.2f}%")
print("\n" + "="*80)
