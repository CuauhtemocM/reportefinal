# 🎨 Dashboard Style Guide

## Color Palette

### Primary Colors

**Navy Blue - #003366**
```
■■■■■ RGB(0, 51, 102)
```
- **Used for:** Page titles (h1), KPI metric values
- **Weight:** Bold (700)
- **Size:** 2.5rem (40px) for titles

**Black - #000000**
```
■■■■■ RGB(0, 0, 0)
```
- **Used for:** Section headers (h2, h3), body text
- **Weight:** Semi-bold (600) for h2, Medium (500) for h3
- **Size:** 1.75rem (28px) for h2, 1.25rem (20px) for h3

**White - #FFFFFF**
```
□□□□□ RGB(255, 255, 255)
```
- **Used for:** Background, card surfaces
- **Creates:** Clean, spacious, modern look

### Accent Colors

**Success Green - #27AE60**
- Positive metrics, growth indicators

**Warning Orange - #F39C12**
- Alerts, medium risk, caution

**Danger Red - #E74C3C**
- Errors, high risk, critical items

**Info Blue - #3498DB**
- Information messages, neutral highlights

---

## Typography

### Header Hierarchy

```
┌─────────────────────────────────────────┐
│  Business Overview (Navy Blue, 40px)    │  ← h1 Page Title
│                                         │
│  Monthly Trends (Black, 28px)          │  ← h2 Section Header
│                                         │
│  Churn Rate Analysis (Black, 20px)     │  ← h3 Subsection
└─────────────────────────────────────────┘
```

### Font Weights
- **h1**: 700 (Bold)
- **h2**: 600 (Semi-bold)
- **h3**: 500 (Medium)
- **Body**: 400 (Regular)

---

## Component Styling

### KPI Cards
```
┌─────────────────────┐
│  Total Users        │  ← Black text
│  872,249            │  ← Navy Blue, large
│  ↑ 5.2%            │  ← Green/Red based on trend
└─────────────────────┘
```
- Background: White
- Border: 1px solid #E0E0E0
- Shadow: Subtle (rgba(0,0,0,0.05))
- Padding: 1.5rem
- Border-radius: 8px

### Chart Containers
```
┌─────────────────────┐
│ Monthly Churn Trend │  ← Black subtitle
├─────────────────────┤
│                     │
│    [Chart Here]     │
│                     │
└─────────────────────┘
```
- Border: 1px solid #E0E0E0
- Background: White
- Shadow: Minimal

---

## Spacing

### Vertical Rhythm
- Between sections: 2rem (32px)
- Between elements: 1rem (16px)
- Between subsections: 1.5rem (24px)

### Padding
- Cards: 1.5rem (24px)
- Page margins: 1rem (16px)

---

## Usage Examples

### Page Header
```python
page_header("Business Overview", "Key metrics and trends")
```
**Result:**
- "Business Overview" → Navy Blue, 40px, bold
- "Key metrics and trends" → Black, 1.1rem, regular

### Section Header
```python
section_header("Monthly Trends", "Historical performance metrics")
```
**Result:**
- "Monthly Trends" → Black, 28px, semi-bold
- "Historical performance metrics" → Black, regular
- Underline: Light gray border

### KPI Cards
```python
kpi_summary_cards(stats)
```
**Result:**
- Title (e.g., "Total Users"): Black
- Value (e.g., "872,249"): Navy Blue
- Delta (e.g., "↑ 5.2%"): Green/Red based on trend

---

## Accessibility

### Contrast Ratios (WCAG AAA Compliant)

✅ **Navy Blue (#003366) on White**: 12.6:1  
✅ **Black (#000000) on White**: 21:1  
✅ **All ratios exceed 7:1 requirement**

### Readability
- Clear hierarchy with size and weight
- High contrast for easy reading
- Consistent spacing for scanning
- Professional appearance

---

## Best Practices

### DO ✅
- Use Navy Blue for important titles
- Use Black for readable body text
- Maintain white space for clarity
- Keep consistent spacing
- Use accent colors sparingly

### DON'T ❌
- Don't use Navy Blue for body text (too dark)
- Don't overuse accent colors
- Don't reduce contrast
- Don't mix font weights randomly
- Don't use emojis in professional views

---

## Quick Reference

| Element | Color | Size | Weight |
|---------|-------|------|--------|
| Page Title | Navy | 40px | 700 |
| Section Header | Black | 28px | 600 |
| Subsection | Black | 20px | 500 |
| Body Text | Black | 16px | 400 |
| KPI Value | Navy | 32px | 600 |
| KPI Label | Black | 14px | 500 |

---

**Style Guide Version:** 1.0  
**Last Updated:** November 17, 2025  
**Status:** Active

