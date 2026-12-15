package insights

import "testing"

func TestServiceConfigGetBoolOption(t *testing.T) {
	tests := []struct {
		name    string
		options map[string]interface{}
		want    bool
	}{
		{name: "yaml true", options: map[string]interface{}{"k": true}, want: true},
		{name: "yaml false", options: map[string]interface{}{"k": false}, want: false},
		{name: "quoted true", options: map[string]interface{}{"k": "true"}, want: true},
		{name: "padded quoted true", options: map[string]interface{}{"k": " TRUE "}, want: true},
		{name: "quoted false", options: map[string]interface{}{"k": "false"}, want: false},
		{name: "unparsable string falls back", options: map[string]interface{}{"k": "yes please"}, want: false},
		{name: "unsupported type falls back", options: map[string]interface{}{"k": 1}, want: false},
		{name: "missing key falls back", options: map[string]interface{}{"other": true}, want: false},
		{name: "nil options falls back", options: nil, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sc := &ServiceConfig{Options: tt.options}
			if got := sc.GetBoolOption("k", false); got != tt.want {
				t.Fatalf("GetBoolOption = %v, want %v", got, tt.want)
			}
		})
	}
}

// The verbose cost diagnostics stay off unless the service asks for them.
func TestCostDiagEnabled(t *testing.T) {
	if CostDiagEnabled(nil) {
		t.Fatal("a nil service must not enable the cost diagnostics")
	}
	if CostDiagEnabled(&ServiceConfig{}) {
		t.Fatal("the cost diagnostics must stay off by default")
	}
	if !CostDiagEnabled(&ServiceConfig{Options: map[string]interface{}{"cost_diag": true}}) {
		t.Fatal("cost_diag: true must enable the cost diagnostics")
	}
	if CostDiagEnabled(&ServiceConfig{Options: map[string]interface{}{"cost_diag": false}}) {
		t.Fatal("cost_diag: false must keep the cost diagnostics off")
	}
}
