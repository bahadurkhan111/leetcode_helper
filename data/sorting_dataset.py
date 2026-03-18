"""
Sorting-focused dataset for training the transformer code helper.
Each entry contains a problem description, a prompt (partial code), and the full solution.
All solutions are Python-only.
"""

SORTING_EXAMPLES = [
    # -------------------------------------------------------------------------
    # Classic sorting algorithms
    # -------------------------------------------------------------------------
    {
        "id": "bubble_sort",
        "algorithm": "bubble_sort",
        "difficulty": "easy",
        "problem": "Implement bubble sort. Repeatedly swap adjacent elements that are in the wrong order until the array is sorted.",
        "prompt": "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):",
        "solution": """\
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr
""",
    },
    {
        "id": "selection_sort",
        "algorithm": "selection_sort",
        "difficulty": "easy",
        "problem": "Implement selection sort. Find the minimum element and place it at the beginning, then repeat for the remaining subarray.",
        "prompt": "def selection_sort(arr):\n    n = len(arr)\n    for i in range(n):",
        "solution": """\
def selection_sort(arr):
    n = len(arr)
    for i in range(n):
        min_idx = i
        for j in range(i + 1, n):
            if arr[j] < arr[min_idx]:
                min_idx = j
        arr[i], arr[min_idx] = arr[min_idx], arr[i]
    return arr
""",
    },
    {
        "id": "insertion_sort",
        "algorithm": "insertion_sort",
        "difficulty": "easy",
        "problem": "Implement insertion sort. Build the sorted array one element at a time by inserting each element into its correct position.",
        "prompt": "def insertion_sort(arr):\n    for i in range(1, len(arr)):",
        "solution": """\
def insertion_sort(arr):
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr
""",
    },
    {
        "id": "merge_sort",
        "algorithm": "merge_sort",
        "difficulty": "medium",
        "problem": "Implement merge sort. Divide the array in half, recursively sort each half, then merge the sorted halves.",
        "prompt": "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr",
        "solution": """\
def merge_sort(arr):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])

    return merge(left, right)


def merge(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result
""",
    },
    {
        "id": "quick_sort",
        "algorithm": "quick_sort",
        "difficulty": "medium",
        "problem": "Implement quick sort using the last element as pivot. Partition the array around the pivot and recursively sort the partitions.",
        "prompt": "def quick_sort(arr, low=0, high=None):\n    if high is None:\n        high = len(arr) - 1",
        "solution": """\
def quick_sort(arr, low=0, high=None):
    if high is None:
        high = len(arr) - 1
    if low < high:
        pi = partition(arr, low, high)
        quick_sort(arr, low, pi - 1)
        quick_sort(arr, pi + 1, high)
    return arr


def partition(arr, low, high):
    pivot = arr[high]
    i = low - 1
    for j in range(low, high):
        if arr[j] <= pivot:
            i += 1
            arr[i], arr[j] = arr[j], arr[i]
    arr[i + 1], arr[high] = arr[high], arr[i + 1]
    return i + 1
""",
    },
    {
        "id": "heap_sort",
        "algorithm": "heap_sort",
        "difficulty": "medium",
        "problem": "Implement heap sort. Build a max-heap from the array, then repeatedly extract the maximum element to sort.",
        "prompt": "def heap_sort(arr):\n    n = len(arr)\n    # Build max heap",
        "solution": """\
def heap_sort(arr):
    n = len(arr)
    # Build max heap
    for i in range(n // 2 - 1, -1, -1):
        heapify(arr, n, i)
    # Extract elements from heap one by one
    for i in range(n - 1, 0, -1):
        arr[0], arr[i] = arr[i], arr[0]
        heapify(arr, i, 0)
    return arr


def heapify(arr, n, i):
    largest = i
    left = 2 * i + 1
    right = 2 * i + 2
    if left < n and arr[left] > arr[largest]:
        largest = left
    if right < n and arr[right] > arr[largest]:
        largest = right
    if largest != i:
        arr[i], arr[largest] = arr[largest], arr[i]
        heapify(arr, n, largest)
""",
    },
    {
        "id": "counting_sort",
        "algorithm": "counting_sort",
        "difficulty": "easy",
        "problem": "Implement counting sort for non-negative integers. Count occurrences of each element and reconstruct the sorted array.",
        "prompt": "def counting_sort(arr):\n    if not arr:\n        return arr\n    max_val = max(arr)",
        "solution": """\
def counting_sort(arr):
    if not arr:
        return arr
    max_val = max(arr)
    count = [0] * (max_val + 1)
    for num in arr:
        count[num] += 1
    result = []
    for i, freq in enumerate(count):
        result.extend([i] * freq)
    return result
""",
    },
    {
        "id": "radix_sort",
        "algorithm": "radix_sort",
        "difficulty": "medium",
        "problem": "Implement radix sort (LSD). Sort integers by processing digits from the least significant to the most significant.",
        "prompt": "def radix_sort(arr):\n    if not arr:\n        return arr\n    max_val = max(arr)\n    exp = 1",
        "solution": """\
def radix_sort(arr):
    if not arr:
        return arr
    max_val = max(arr)
    exp = 1
    while max_val // exp > 0:
        arr = counting_sort_by_digit(arr, exp)
        exp *= 10
    return arr


def counting_sort_by_digit(arr, exp):
    n = len(arr)
    output = [0] * n
    count = [0] * 10
    for num in arr:
        index = (num // exp) % 10
        count[index] += 1
    for i in range(1, 10):
        count[i] += count[i - 1]
    for i in range(n - 1, -1, -1):
        index = (arr[i] // exp) % 10
        output[count[index] - 1] = arr[i]
        count[index] -= 1
    return output
""",
    },
    {
        "id": "shell_sort",
        "algorithm": "shell_sort",
        "difficulty": "medium",
        "problem": "Implement shell sort. Sort elements far apart first, then reduce the gap. Uses insertion sort on gapped sequences.",
        "prompt": "def shell_sort(arr):\n    n = len(arr)\n    gap = n // 2\n    while gap > 0:",
        "solution": """\
def shell_sort(arr):
    n = len(arr)
    gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            temp = arr[i]
            j = i
            while j >= gap and arr[j - gap] > temp:
                arr[j] = arr[j - gap]
                j -= gap
            arr[j] = temp
        gap //= 2
    return arr
""",
    },
    # -------------------------------------------------------------------------
    # LeetCode-style sorting problems
    # -------------------------------------------------------------------------
    {
        "id": "sort_colors",
        "algorithm": "three_way_partition",
        "difficulty": "medium",
        "problem": (
            "LeetCode 75 - Sort Colors. Given an array with values 0, 1, 2 "
            "representing red, white, and blue, sort them in-place so that "
            "same colors are adjacent. Use the Dutch National Flag algorithm."
        ),
        "prompt": "def sortColors(nums):\n    low, mid, high = 0, 0, len(nums) - 1\n    while mid <= high:",
        "solution": """\
def sortColors(nums):
    low, mid, high = 0, 0, len(nums) - 1
    while mid <= high:
        if nums[mid] == 0:
            nums[low], nums[mid] = nums[mid], nums[low]
            low += 1
            mid += 1
        elif nums[mid] == 1:
            mid += 1
        else:
            nums[mid], nums[high] = nums[high], nums[mid]
            high -= 1
""",
    },
    {
        "id": "kth_largest",
        "algorithm": "quickselect",
        "difficulty": "medium",
        "problem": (
            "LeetCode 215 - Kth Largest Element in an Array. "
            "Find the kth largest element using QuickSelect (average O(n))."
        ),
        "prompt": "def findKthLargest(nums, k):\n    # Use QuickSelect\n    k = len(nums) - k",
        "solution": """\
def findKthLargest(nums, k):
    # Use QuickSelect - find the (len-k)th smallest
    k = len(nums) - k

    def quick_select(lo, hi):
        pivot = nums[hi]
        p = lo
        for i in range(lo, hi):
            if nums[i] <= pivot:
                nums[p], nums[i] = nums[i], nums[p]
                p += 1
        nums[p], nums[hi] = nums[hi], nums[p]
        if p == k:
            return nums[p]
        elif p < k:
            return quick_select(p + 1, hi)
        else:
            return quick_select(lo, p - 1)

    return quick_select(0, len(nums) - 1)
""",
    },
    {
        "id": "sort_list",
        "algorithm": "merge_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 148 - Sort List. Sort a linked list in O(n log n) time "
            "using O(1) extra space. Use bottom-up merge sort."
        ),
        "prompt": (
            "class ListNode:\n"
            "    def __init__(self, val=0, next=None):\n"
            "        self.val = val\n"
            "        self.next = next\n\n"
            "def sortList(head):\n"
            "    if not head or not head.next:\n"
            "        return head"
        ),
        "solution": """\
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


def sortList(head):
    if not head or not head.next:
        return head

    # Find middle using slow/fast pointers
    slow, fast = head, head.next
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next

    mid = slow.next
    slow.next = None  # split the list

    left = sortList(head)
    right = sortList(mid)

    return merge_lists(left, right)


def merge_lists(l1, l2):
    dummy = ListNode(0)
    curr = dummy
    while l1 and l2:
        if l1.val <= l2.val:
            curr.next = l1
            l1 = l1.next
        else:
            curr.next = l2
            l2 = l2.next
        curr = curr.next
    curr.next = l1 if l1 else l2
    return dummy.next
""",
    },
    {
        "id": "merge_intervals",
        "algorithm": "sort_then_merge",
        "difficulty": "medium",
        "problem": (
            "LeetCode 56 - Merge Intervals. Given an array of intervals, "
            "merge all overlapping intervals and return the non-overlapping result."
        ),
        "prompt": "def merge(intervals):\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])",
        "solution": """\
def merge(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
""",
    },
    {
        "id": "largest_number",
        "algorithm": "custom_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 179 - Largest Number. Given a list of non-negative integers, "
            "arrange them to form the largest possible number and return it as a string."
        ),
        "prompt": "from functools import cmp_to_key\n\ndef largestNumber(nums):\n    nums = [str(n) for n in nums]",
        "solution": """\
from functools import cmp_to_key


def largestNumber(nums):
    nums = [str(n) for n in nums]

    def compare(a, b):
        if a + b > b + a:
            return -1
        elif a + b < b + a:
            return 1
        return 0

    nums.sort(key=cmp_to_key(compare))
    result = ''.join(nums)
    return '0' if result[0] == '0' else result
""",
    },
    {
        "id": "wiggle_sort",
        "algorithm": "wiggle_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 280 - Wiggle Sort. Reorder an array in-place such that "
            "nums[0] <= nums[1] >= nums[2] <= nums[3] >= nums[4]..."
        ),
        "prompt": "def wiggleSort(nums):\n    for i in range(1, len(nums)):",
        "solution": """\
def wiggleSort(nums):
    for i in range(1, len(nums)):
        if (i % 2 == 1 and nums[i] < nums[i - 1]) or \
           (i % 2 == 0 and nums[i] > nums[i - 1]):
            nums[i], nums[i - 1] = nums[i - 1], nums[i]
""",
    },
    {
        "id": "top_k_frequent",
        "algorithm": "bucket_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 347 - Top K Frequent Elements. "
            "Return the k most frequent elements using bucket sort for O(n) time."
        ),
        "prompt": "def topKFrequent(nums, k):\n    count = {}\n    for n in nums:\n        count[n] = count.get(n, 0) + 1\n    freq = [[] for _ in range(len(nums) + 1)]",
        "solution": """\
def topKFrequent(nums, k):
    count = {}
    for n in nums:
        count[n] = count.get(n, 0) + 1

    freq = [[] for _ in range(len(nums) + 1)]
    for num, cnt in count.items():
        freq[cnt].append(num)

    result = []
    for i in range(len(freq) - 1, 0, -1):
        for num in freq[i]:
            result.append(num)
            if len(result) == k:
                return result
    return result
""",
    },
    {
        "id": "meeting_rooms_ii",
        "algorithm": "sort_heap",
        "difficulty": "medium",
        "problem": (
            "LeetCode 253 - Meeting Rooms II. "
            "Given a list of meeting time intervals, find the minimum number of conference rooms required."
        ),
        "prompt": "import heapq\n\ndef minMeetingRooms(intervals):\n    if not intervals:\n        return 0\n    intervals.sort(key=lambda x: x[0])",
        "solution": """\
import heapq


def minMeetingRooms(intervals):
    if not intervals:
        return 0
    intervals.sort(key=lambda x: x[0])
    heap = []  # min-heap of end times
    for start, end in intervals:
        if heap and heap[0] <= start:
            heapq.heapreplace(heap, end)
        else:
            heapq.heappush(heap, end)
    return len(heap)
""",
    },
    {
        "id": "sort_array_by_parity",
        "algorithm": "two_pointer",
        "difficulty": "easy",
        "problem": (
            "LeetCode 905 - Sort Array By Parity. "
            "Move all even integers to the beginning and all odd integers to the end in-place."
        ),
        "prompt": "def sortArrayByParity(nums):\n    left, right = 0, len(nums) - 1\n    while left < right:",
        "solution": """\
def sortArrayByParity(nums):
    left, right = 0, len(nums) - 1
    while left < right:
        if nums[left] % 2 > nums[right] % 2:
            nums[left], nums[right] = nums[right], nums[left]
        if nums[left] % 2 == 0:
            left += 1
        if nums[right] % 2 == 1:
            right -= 1
    return nums
""",
    },
    {
        "id": "sort_characters_by_frequency",
        "algorithm": "bucket_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 451 - Sort Characters By Frequency. "
            "Sort a string in decreasing order based on character frequency."
        ),
        "prompt": "from collections import Counter\n\ndef frequencySort(s):\n    freq = Counter(s)\n    buckets = [''] * (len(s) + 1)",
        "solution": """\
from collections import Counter


def frequencySort(s):
    freq = Counter(s)
    buckets = [''] * (len(s) + 1)
    for char, count in freq.items():
        buckets[count] += char * count
    return ''.join(reversed(buckets))
""",
    },
    {
        "id": "h_index",
        "algorithm": "sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 274 - H-Index. Given an array of citations, "
            "compute the h-index: the maximum h such that h papers have at least h citations."
        ),
        "prompt": "def hIndex(citations):\n    citations.sort(reverse=True)\n    h = 0",
        "solution": """\
def hIndex(citations):
    citations.sort(reverse=True)
    h = 0
    for i, c in enumerate(citations):
        if c >= i + 1:
            h = i + 1
        else:
            break
    return h
""",
    },
    {
        "id": "minimum_number_of_arrows",
        "algorithm": "greedy_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 452 - Minimum Number of Arrows to Burst Balloons. "
            "Find the minimum number of arrows to burst all balloons, where each balloon spans [x_start, x_end]."
        ),
        "prompt": "def findMinArrowShots(points):\n    if not points:\n        return 0\n    points.sort(key=lambda x: x[1])",
        "solution": """\
def findMinArrowShots(points):
    if not points:
        return 0
    points.sort(key=lambda x: x[1])
    arrows = 1
    end = points[0][1]
    for start, finish in points[1:]:
        if start > end:
            arrows += 1
            end = finish
    return arrows
""",
    },
    {
        "id": "non_overlapping_intervals",
        "algorithm": "greedy_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 435 - Non-overlapping Intervals. "
            "Find the minimum number of intervals to remove to make the rest non-overlapping."
        ),
        "prompt": "def eraseOverlapIntervals(intervals):\n    if not intervals:\n        return 0\n    intervals.sort(key=lambda x: x[1])\n    count = 0\n    end = intervals[0][1]",
        "solution": """\
def eraseOverlapIntervals(intervals):
    if not intervals:
        return 0
    intervals.sort(key=lambda x: x[1])
    count = 0
    end = intervals[0][1]
    for start, finish in intervals[1:]:
        if start < end:
            count += 1
        else:
            end = finish
    return count
""",
    },
    {
        "id": "custom_sort_string",
        "algorithm": "custom_sort",
        "difficulty": "medium",
        "problem": (
            "LeetCode 791 - Custom Sort String. "
            "Given an order string and a string s, permute s so that characters "
            "appear in the order defined by order. Characters not in order can be in any position."
        ),
        "prompt": "def customSortString(order, s):\n    priority = {c: i for i, c in enumerate(order)}",
        "solution": """\
def customSortString(order, s):
    priority = {c: i for i, c in enumerate(order)}
    return ''.join(sorted(s, key=lambda c: priority.get(c, len(order))))
""",
    },
]


def get_all_examples():
    """Return the full dataset."""
    return SORTING_EXAMPLES


def get_train_val_split(val_ratio=0.15):
    """
    Split the dataset into training and validation sets.
    Returns (train_examples, val_examples).
    """
    import random
    data = SORTING_EXAMPLES[:]
    random.seed(42)
    random.shuffle(data)
    split = max(1, int(len(data) * (1 - val_ratio)))
    return data[:split], data[split:]


def build_corpus(examples=None, use_solution=True):
    """
    Build a single text corpus from all examples.
    Each example is represented as:
        <|problem|>...<|code|>...<|end|>
    """
    if examples is None:
        examples = SORTING_EXAMPLES
    parts = []
    for ex in examples:
        if use_solution:
            text = f"<|problem|>{ex['problem']}<|code|>{ex['solution']}<|end|>"
        else:
            text = f"<|problem|>{ex['problem']}<|code|>{ex['prompt']}"
        parts.append(text)
    return "\n".join(parts)


if __name__ == "__main__":
    train, val = get_train_val_split()
    print(f"Total examples : {len(SORTING_EXAMPLES)}")
    print(f"Train examples : {len(train)}")
    print(f"Val   examples : {len(val)}")
    print("\nAlgorithms covered:")
    algos = sorted({ex["algorithm"] for ex in SORTING_EXAMPLES})
    for a in algos:
        print(f"  - {a}")
