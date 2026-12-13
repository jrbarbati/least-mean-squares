package lms

import (
	"errors"
	"math"
)

var (
	ErrNoInputs          = errors.New("no inputs vectors provided")
	ErrInvalidInput      = errors.New("input vectors have invalid values")
	ErrZeroPower         = errors.New("input vectors have no power; learning rate is unbound")
	ErrDimensionMismatch = errors.New("input and weight vectors have different dimensions")
)

const (
	recommendedMuFraction = 0.07
)

type LMS struct {
	learningRate float64
}

func New(learningRate float64) LMS {
	return LMS{
		learningRate: learningRate,
	}
}

// UpdateWeights updates the weights of the LMS algorithm using the given input, weights, and desired output.
// w(new) = w(old) + (2 * mu * e * x)
// where (error) e = d - (w dot x)
// Stable for 0 < μ < 1/tr(R); see DetermineLearningRate.
func (lms LMS) UpdateWeights(input, weights []float64, desired float64) ([]float64, error) {
	if len(input) != len(weights) {
		return nil, ErrDimensionMismatch
	}

	e := desired - dot(weights, input)
	step := 2 * lms.learningRate * e

	for i, x := range input {
		weights[i] += step * x
	}

	return weights, nil
}

// DetermineLearningRate calculates the learning rate based on the input space
// returns the max possible learning rate along with a recommended learning rate and an error if one occurred
func DetermineLearningRate(inputs [][]float64) (float64, float64, error) {
	if len(inputs) == 0 {
		return 0, 0, ErrNoInputs
	}

	ip := inputPower(inputs)

	if ip == 0 {
		return 0, 0, ErrZeroPower
	}

	if math.IsNaN(ip) || math.IsInf(ip, 0) {
		return 0, 0, ErrInvalidInput
	}

	maxMu := 2 / ip

	return maxMu, maxMu * recommendedMuFraction, nil
}

func inputPower(inputs [][]float64) float64 {
	var totalPower float64

	for _, input := range inputs {
		totalPower += power(input)
	}

	return totalPower / float64(len(inputs))
}

func power(input []float64) float64 {
	var p float64

	for _, n := range input {
		p += n * n
	}

	return p
}

func dot(a, b []float64) float64 {
	var sum float64

	for i := range a {
		sum += a[i] * b[i]
	}

	return sum
}
