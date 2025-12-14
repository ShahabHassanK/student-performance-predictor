# Student Performance Predictor

A professional web application that predicts student academic performance (Pass/Fail) using Bayesian Belief Networks with an interactive Streamlit interface.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/license-Educational-green.svg)

## Overview

This system uses a 7-variable Bayesian Belief Network to model the probabilistic relationships between student factors and academic performance. The model incorporates evidence-based educational research to provide accurate predictions and insights.

## Features

- **Interactive Web Interface** - Clean, professional GUI built with Streamlit
- **Real-time Predictions** - Instant probability calculations using Variable Elimination
- **7-Variable BBN Model** - Justified causal relationships based on educational research
- **Network Visualization** - Interactive graph showing variable dependencies
- **CPT Tables Viewer** - Examine conditional probability distributions
- **Example Scenarios** - Pre-calculated predictions for common student profiles

## Network Structure

```
     [Study Hours]    [Attendance]    [Sleep Quality]
          ↓               ↓ ↓               ↓
     [Assignment] ← ← [Class Part.]  [Concentration]
          ↓               ↓               ↓
                  [Final Result]
```

### Variables

**Root Nodes (Evidence Inputs):**
- Study Hours: Low (0-5 hrs/week), Medium (5-15 hrs/week), High (15+ hrs/week)
- Attendance: Low (<60%), Medium (60-85%), High (>85%)
- Sleep Quality: Poor, Good

**Intermediate Nodes:**
- Concentration: Poor, Good
- Class Participation: Low, High
- Assignment Score: Low, High

**Target Node:**
- Final Result: Fail, Pass

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/student-performance-predictor.git
cd student-performance-predictor
```

2. Create a virtual environment (recommended):
```bash
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On macOS/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
streamlit run app.py
```

5. Open your browser to `http://localhost:8501`

## Usage

1. **Set Evidence Variables** - Use the sidebar to configure known student characteristics
2. **View Prediction** - See the Pass/Fail prediction with probability distribution
3. **Explore Network** - Visualize the BBN structure and variable relationships
4. **Check CPT Tables** - Examine the conditional probability tables
5. **Compare Scenarios** - Review example predictions for different student profiles

## Example Predictions

| Scenario | Pass Probability |
|----------|-----------------|
| Prior (no evidence) | 45.68% |
| Ideal Student | 82.84% |
| Struggling Student | 7.93% |
| High Study Only | 58.03% |
| Low Attendance Only | 24.58% |

## Project Structure

```
student_performance_bbn/
├── app.py              # Streamlit GUI application
├── bbn_model.py        # BBN model definition and inference
├── documentation.md    # Complete documentation with calculations
├── requirements.txt    # Python dependencies
├── .gitignore         # Git ignore file
└── README.md          # This file
```

## Technology Stack

- **[pgmpy](https://pgmpy.org/)** - Bayesian Network modeling and inference
- **[Streamlit](https://streamlit.io/)** - Web application framework
- **[NetworkX](https://networkx.org/)** - Graph structure and algorithms
- **[Pyvis](https://pyvis.readthedocs.io/)** - Interactive network visualization
- **[Matplotlib](https://matplotlib.org/)** - Static visualizations
- **[Pandas](https://pandas.pydata.org/)** - Data manipulation
- **[NumPy](https://numpy.org/)** - Numerical computing

## Model Details

### Why Bayesian Belief Networks?

1. **Handles Uncertainty** - Student performance involves probabilistic relationships
2. **Explainable AI** - Every prediction can be traced through the network
3. **Prior Knowledge Integration** - CPTs encode educational research insights
4. **Bi-directional Inference** - Can reason both forward (prediction) and backward (diagnosis)
5. **Handles Missing Data** - Works with incomplete evidence

### Inference Method

The system uses **Variable Elimination** for exact probabilistic inference, ensuring accurate probability calculations for all possible evidence combinations.

## Documentation

See [`documentation.md`](documentation.md) for:
- Complete CPT tables with justifications
- 10 detailed query calculations
- Model validation
- Educational research basis

## Contributing

This is an educational project. If you'd like to contribute improvements:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## License

This project is for educational purposes (AI Course Semester Project).

## Acknowledgments

- Built using the pgmpy library for Bayesian Network modeling
- Educational research insights from academic literature on student performance factors
- Streamlit for providing an excellent framework for data applications

## Contact

For questions or feedback about this project, please open an issue on GitHub.

---

**Created:** December 2024  
**Course:** Artificial Intelligence Lab  
**Purpose:** Semester Final Project
