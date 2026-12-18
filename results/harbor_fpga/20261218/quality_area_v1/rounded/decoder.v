module decoder(input clk, input reset, input valid,
               input signed [15:0] sample, output reg signed [15:0] correction);
    always @(posedge clk) begin
        if (reset) correction <= 0;
        else if (valid) correction <= {sample[15:4], 4'b0000};
    end
endmodule
