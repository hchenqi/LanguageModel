# Learnable Mapping

## 1D mapping of floating point numbers (continuous)

initialization:
- select a target function and generate x-y pairs with random x values as dataset, like y=sin(1/x) in [0.01, 1]
- initialize the mapping table with evenly distributed x values and constant y values, indexed on x

inference:
- given an input x, find its nearest neighbors, output the interpolation of their mapped values as y

training:
- given an input pair (x, y), find nearest neighbors of x, with the difference of the inferenced value and actual value as loss, move their mapped values closer to y with closer points moving faster, update with batches of input
- generate more random points in between if there's a large gap between consecutive x values in the index, or when their mapped values differ greatly, with y values as linear interpolation of mapped values
- merge two points if both x and y values are close enough, or remove the middle point if it's close to the interpolation of it's neighbors, merging could happen less frequently than generation of new points
- stop if the loss becomes small enough

## 1D mapping of floating point numbers (discrete, one to one)

initialization:
- generate x-y pairs with random x, y values as dataset, x values unique
- initialize the mapping table with evenly distributed x values and constant (or random) y values, indexed on x

inference:
- given an input x, find its nearest neighbor, output the mapped value y

training:
- given an input pair (x, y), find nearest neighbors of x, move them close to x and move their mapped values closer to y with closer points moving faster, update with batches of input
- split a point with multiple nearby random points if it is dragged in different directions
- merge two points if both x and y values are close enough
- stop if stabilizes

## 1D mapping of floating point numbers (discrete, one to many)
