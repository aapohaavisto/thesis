with open("GAP1.xml.sparseX.GAP_2026_2_2_120_20_56_29_6232") as f:
    numbers = [float(line.strip()) for line in f]

over = 0
nz = 0
if not numbers:
    print("File is empty")
else:
    current_type = numbers[0] == 0   # True if zero, False if non-zero
    length = 1

    for num in numbers[1:]:
        if (num == 0) == current_type:
            length += 1
        else:
            print(f"{'zeros' if current_type else 'nonzeros'}: length={length}")
            if current_type and length > 1000:  # check before resetting
                over += 1
            if not current_type:  # check before resetting
                nz += length
            current_type = (num == 0)
            length = 1

    # Check the last run
    print(f"{'zeros' if current_type else 'nonzeros'}: length={length}")
    if current_type and length > 1000:
        over += 1

print("Number of zero-blocks longer than 1000:", over)
print ("Total non-zeros:", nz)
