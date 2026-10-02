# Programming in Action: Can we trust the temperature record?

MSc AI in Science · Two-hour project

## Introduction

In this project, you will test all of the intended learning outcomes for week 1. You will be given a scientific task and will then plan, write and execute a computer program in Python to complete this task. In the process, you will need to employ the foundational elements of Python: variables, operations, logical flow controls and functions. You will also need to input data from a file.

We encourage you to work collaboratively with other students. This project will not be marked but you will receive formative feedback from teachers during the session.

## Your scientific task

A laboratory is testing a chamber used to keep experimental samples at a stable temperature. A sensor records the temperature every ten minutes, but some observations are missing and others fall outside the sensor's measurement range.

Using Python, investigate this question:

**What was the mean of the usable temperature readings, and what fraction of usable readings exceeded the experiment's target temperature?**

You will create your own programming environment and Jupyter notebook, read the supplied data, implement and check an analysis, and save your results. Use Markdown cells to explain your reasoning. Your notebook is a working scientific record and will not itself be marked.

## Dataset and scientific rules

The supplied file, `temperatures_Week_1.txt`, contains a small synthetic dataset created for this exercise. Each line contains one numerical reading, in chronological order. There is no header, and temperatures are in degrees Celsius.

Apply these rules:

- The sensor's stated measurement range is **0–50°C, including both endpoints**.
- **−999** represents a missing reading; it is not a measured temperature.
- A reading is usable if it is not missing and lies within the stated measurement range.
- Exclude all missing and out-of-range readings from the mean and the exceedance fraction. Count each excluded reading once.
- The experiment's target temperature is **25°C**.
- An exceedance is a usable reading **strictly greater than** the target. A reading equal to the target is not an exceedance.
- Calculate the exceedance fraction using the number of usable readings as the denominator.

These rules define usability for this exercise. A reading inside the measurement range is not necessarily an accurate measurement.

## Required work

### 1. Set up your workspace

Create a Python environment using the approach practised in the previous session, make Jupyter available in that environment, and create a new notebook. Record the environment setup steps and Python version briefly in your notebook.

If local setup is still preventing progress after about 15 minutes, switch to an online Google Colab notebook. If you use Colab, record this and briefly describe where local setup stopped.

### 2. Plan and implement your analysis

Before writing the analysis, describe your scientific algorithm as a short sequence of steps in a Markdown cell.

Write a program that reads the measurements from `temperatures_Week_1.txt` and reports:

- The total number of readings.
- The number of usable readings.
- The number of excluded readings.
- The mean usable temperature, in degrees Celsius.
- The number of usable readings exceeding the target.
- The exceedance fraction, also expressed as a percentage.

Read the supplied file rather than copying its measurements into your code. Represent the target and measurement limits using named variables. Your implementation must use a loop, conditional statements, and at least one function that you define and call. Your function must take at least one parameter and return a value used by the program. Choose a meaningful part of the analysis to put in the function.

Use the basic Python techniques covered in teaching. Additional analysis libraries and plots are not required. Choose your own notebook structure and implementation.

### 3. Check your program

Create a small example for which you can independently calculate the expected results. Compare those results with your program's output and record whether they agree.

Also check how your program treats readings exactly at the measurement limits and exactly at the target, as well as a missing or out-of-range reading. Keep the supplied dataset unchanged when making these checks, and ensure your final reported results refer to it.

### 4. Explain your decisions

Use brief Markdown explanations, totalling approximately 200–300 words across the notebook, to address the following alongside your algorithm and checks:

- How does one part of your code implement a step in your scientific algorithm?
- Why is Python suitable for this task? Give two reasons connected to the work and one limitation or trade-off.
- Identify examples of an integer, a floating-point number, a Boolean value, and a string in your program. Explain what each represents and why its type is appropriate.
- What can you conclude from the exceedance fraction? Explain one limitation of using it to estimate the proportion of the entire experiment spent above the target, considering missing or excluded observations.
- How do the readings held in variables while your program runs differ from the input file and a saved output file? Relate your explanation to working memory and long-term storage, and explain what happens when you restart the kernel.

### 5. Save and reproduce your results

Have your program write its results to a new plain-text file called `temperature_summary.txt`. Include clear labels, units where appropriate, the input filename, and the target and measurement limits used.

Restart the notebook kernel and run all cells from beginning to end. Check that the analysis completes and recreates the summary file. For Colab, use the equivalent restart-session and run-all actions; ensure the input file is available again if necessary. Record any file-placement or setup instructions another person would need to reproduce your analysis.

Keep your notebook and results file. If using Colab, download copies before ending the session.

## Optional extensions

Complete the core investigation first. These extensions are optional; neither is needed to complete the core project.

**Extension 1 — Change the target.** Investigate how the exceedance fraction changes for several target temperatures of your choice. Explain the pattern, including why changing the target may sometimes leave the fraction unchanged. Preserve a clearly labelled result for the original 25°C target.

**Extension 2 — No usable readings.** Adapt your program so that a file containing no usable readings produces an informative message instead of failing or reporting a misleading mean or fraction. Check this behaviour using a separate small test file.

## Suggested time budget

Allow 15 minutes for setup, 10 minutes for planning, 50 minutes for reading data and implementing the analysis, 15 minutes for verification, 15 minutes for interpretation and saving results, and 15 minutes for restarting, rerunning, and final checks. Write brief explanations as you work.
