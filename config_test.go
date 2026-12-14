package insights

import "testing"

func TestServiceConfigGetIntOption(t *testing.T) {
	tests := []struct {
		name     string
		options  map[string]interface{}
		key      string
		fallback int
		want     int
	}{
		{name: "string value", options: map[string]interface{}{"k": "12"}, key: "k", fallback: 8, want: 12},
		{name: "padded string value", options: map[string]interface{}{"k": " 12 "}, key: "k", fallback: 8, want: 12},
		{name: "int value", options: map[string]interface{}{"k": 5}, key: "k", fallback: 8, want: 5},
		{name: "int64 value", options: map[string]interface{}{"k": int64(44000)}, key: "k", fallback: 0, want: 44000},
		{name: "whole float64 value", options: map[string]interface{}{"k": float64(30000)}, key: "k", fallback: 0, want: 30000},
		{name: "fractional float64 falls back", options: map[string]interface{}{"k": 2.5}, key: "k", fallback: 8, want: 8},
		{name: "negative int falls back", options: map[string]interface{}{"k": -3}, key: "k", fallback: 8, want: 8},
		{name: "negative string falls back", options: map[string]interface{}{"k": "-3"}, key: "k", fallback: 8, want: 8},
		{name: "zero falls back", options: map[string]interface{}{"k": 0}, key: "k", fallback: 8, want: 8},
		{name: "invalid string falls back", options: map[string]interface{}{"k": "abc"}, key: "k", fallback: 8, want: 8},
		{name: "empty string falls back", options: map[string]interface{}{"k": ""}, key: "k", fallback: 8, want: 8},
		{name: "unsupported type falls back", options: map[string]interface{}{"k": true}, key: "k", fallback: 8, want: 8},
		{name: "missing key falls back", options: map[string]interface{}{"other": 5}, key: "k", fallback: 8, want: 8},
		{name: "nil options falls back", options: nil, key: "k", fallback: 8, want: 8},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sc := &ServiceConfig{Options: tt.options}
			if got := sc.GetIntOption(tt.key, tt.fallback); got != tt.want {
				t.Fatalf("GetIntOption(%q, %d) = %d, want %d", tt.key, tt.fallback, got, tt.want)
			}
		})
	}
}
