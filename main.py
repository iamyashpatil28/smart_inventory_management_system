#IMPORTS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import ast

inventory_df = pd.DataFrame()

def table_attributes(data):
    for column in data.columns:
        print(column)

    return (list(data.columns))

def table_column_adder(data):
    print("Enter Name Of Column:")
    name = input(": ").lower()

    print("Would you like to add scalar values column(1) or Calculated Columns(2):")
    while True:
        try:
            choice = int(input(" "))
            if choice in{1,2}:
                break
            print("Input must  be in {1,2}")
        except ValueError:
            print("Invalid Input Type, Try again")

    if choice == 1:
        print("Enter Scalar Value:")
        value = input(": ")
        try:
            value = float(value)
            if value.is_integer():
                value = int(value)
            else:
                pass
        except ValueError:
            pass
        data[name] = value

    else:
        print("Enter Columns Operation:")
        operation = input(": ")
        data[name] = data.eval(operation)

    return data

def table_weighted_filter(data,num):
    print("Eneter columns with weights")
    print("example: ('column1',weight1,1),('column2',weight2,-1),...")
    weights = input(": ")
    weights = list(ast.literal_eval(f"[{weights}]"))
    print(weights)

    value_range = data.select_dtypes(include="number").max() - data.select_dtypes(include="number").min()
    min_val = data.select_dtypes(include ='number').min()
    data_normalized = pd.DataFrame()
    for column in data.columns:
        try:
            if value_range[column] == 0:
                data_normalized[column] = 0

            else:
                data_normalized[column] = (data[column] - min_val[column ])/ value_range[column]
        except KeyError:
            pass
    for x in weights:
        if x[2] >= 0 :
            data_normalized[x[0]] = x[1]*data_normalized[x[0]]
        else:
            data_normalized[x[0]] = x[1]*(1 - data_normalized[x[0]])

    data['weighted_values'] = data_normalized.sum(axis=1, numeric_only=True)

    data.sort_values("weighted_values", ascending=False,inplace = True)

    data = data.drop(columns=["weighted_values"])

    print(data.head(num))

    return data.head(num)