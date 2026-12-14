/* Feature Matrix
 * StrategyName: StratGenDataPrinter
 * EntryParams: 0
 * ExitParams: 1
 * HASPT: 0
 * HASSL: 0
 * HASTRAIL: 0
 * NBarsExit: 0
 * NBarsProfit: 0
 * ExitByIndicator: 0
 * IsExitOnSessionClose: 1
 * IsPTBigger: 0
 * IsMonthlyPT: 0
 * IsMonthlySL: 0
 * BarSize: 1 Minute
 * TradingHours: US Equities RTH
 * AvgHoldDays: 
 * SourceFile: Strategies\StratGenDataPrinter.cs
 */
#region Using Declarations
using System;
using System.IO;
using System.Text;
using Microsoft.CSharp;
using System.Collections.Generic;
using System.Collections;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
using System.Globalization;
#endregion

// This namespace holds strategies in this folder and is required. Do not change it.
namespace NinjaTrader.NinjaScript.Strategies
{
    public class StratGenDataPrinter : Strategy
    {
        private StringBuilder csvBuilder; // Stores CSV content in memory
        private string filePath = null; // File path to save the CSV file
        private bool headerWritten;
        private Indicators.COT cot;

        /// <summary>
        /// Handles state changes of the strategy (initialization, termination, etc.)
        /// </summary>
        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                // Strategy configuration
                Description = "Exports OHLCV data to a CSV file for use in StratGen.";
                Name = "StratGenDataPrinter";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds = 30;
                IsFillLimitOnTouch = false;
                MaximumBarsLookBack = MaximumBarsLookBack.TwoHundredFiftySix;
                OrderFillResolution = OrderFillResolution.Standard;
                Slippage = 0;
                StartBehavior = StartBehavior.WaitUntilFlat;
                TimeInForce = TimeInForce.Gtc;
                TraceOrders = false;
                RealtimeErrorHandling = RealtimeErrorHandling.StopCancelClose;
                StopTargetHandling = StopTargetHandling.PerEntryExecution;
                BarsRequiredToTrade = 1;
				bulk = false;
                // Disable this property for performance gains in Strategy Analyzer optimizations
                IncludeTradeHistoryInBacktest = false;
                IsInstantiatedOnEachOptimizationIteration = false;

                // Initialize CSV builder
                csvBuilder = new StringBuilder();
				fileName = "Data";
                headerWritten = false;
            }
            else if (State == State.DataLoaded)
            {
                cot = COT(4);
            }
            else if (State == State.Terminated)
            {
                // Save the CSV data when the strategy is terminated
                if (!string.IsNullOrEmpty(filePath) && csvBuilder.Length > 1)
                {
                    File.WriteAllText(filePath, csvBuilder.ToString());
                }
            }
        }

        /// <summary>
        /// Called on each new bar update.
        /// Appends OHLCV data to the CSV string.
        /// </summary>
        protected override void OnBarUpdate()
        {
            // Set file path dynamically on the first bar update
            if (CurrentBar == 1)
            {
                string desktopPath = Environment.GetFolderPath(Environment.SpecialFolder.Desktop);
                if (bulk) filePath = Path.Combine(desktopPath, Instrument.MasterInstrument.Name + BarsPeriod.Value + ".csv");
				else filePath = Path.Combine(desktopPath, fileName + ".csv");
            }
			
			

            if (!headerWritten)
            {
                csvBuilder.AppendLine("Time,Open,High,Low,Close,Volume,OpenInterest");
                headerWritten = true;
            }

            double openInterest = 0;
            if (cot != null)
            {
                try
                {
                    double val = cot.Cot4[0];
                    if (!double.IsNaN(val))
                        openInterest = val;
                }
                catch
                {
                    openInterest = 0;
                }
            }

            // Append OHLCV + OpenInterest data in CSV format.
            // Use a parser-compatible local timestamp format expected by StratGen/QC custom reader.
            csvBuilder.AppendLine(
			    Time[0].ToString("MM/dd/yyyy HH:mm:ss", CultureInfo.InvariantCulture) + "," +
			    Open[0].ToString("G", CultureInfo.InvariantCulture) + "," +
			    High[0].ToString("G", CultureInfo.InvariantCulture) + "," +
			    Low[0].ToString("G", CultureInfo.InvariantCulture) + "," +
			    Close[0].ToString("G", CultureInfo.InvariantCulture) + "," +
			    Volume[0].ToString(CultureInfo.InvariantCulture) + "," +
			    openInterest.ToString(CultureInfo.InvariantCulture)
			);
        }
		
		[NinjaScriptProperty]
        [Display(ResourceType = typeof(Custom.Resource), Name = "File Name", Order = 1)]
        public string fileName
        { get; set; }
		
		[NinjaScriptProperty]
        [Display(ResourceType = typeof(Custom.Resource), Name = "Bulk", Order = 1)]
        public bool bulk
        { get; set; }
    }
}
